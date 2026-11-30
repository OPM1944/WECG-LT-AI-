"""End-to-end head primitives for NoiseLift spatial population readout.

The learned projection has 16 unique columns.  Each column is materialized on
four exact LTsim output channels.  Electrical logic only thresholds and counts
the four bits; the learned 16-to-class decoder remains an optical MVM.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .ltsim_layers import LTSimMVMRunner, MVMCache
from .probit_training import ProbitNoiseModel
from .qat import (
    fake_quant_uint_ste_with_scale,
    fake_quant_weight_bias_per_output_ste_with_scale,
)


@dataclass(frozen=True)
class NoiseLiftHeadSpec:
    input_dim: int = 192
    latent_dim: int = 16
    replicas: int = 4

    def validate(self) -> None:
        if self.input_dim <= 0 or self.latent_dim <= 0 or self.replicas <= 0:
            raise ValueError("NoiseLift dimensions must be positive")

    @property
    def physical_outputs(self) -> int:
        return self.latent_dim * self.replicas

    @property
    def unique_head_parameters(self) -> int:
        return self.input_dim * self.latent_dim + self.latent_dim

    @property
    def physical_head_macs(self) -> int:
        return self.input_dim * self.physical_outputs


@dataclass(frozen=True)
class NoiseLiftForward:
    scores: Tensor
    latent_decoded_margin: Tensor
    latent_code_margin: Tensor
    centered_code_margin: Tensor
    normalized_margin: Tensor
    firing_probability: Tensor
    expected_count: Tensor
    head_weight_scale: Tensor


@dataclass(frozen=True)
class NoiseLiftLoss:
    total: Tensor
    classification: Tensor
    operating_window: Tensor
    probability_balance: Tensor


def validate_physical_groups(groups: Tensor, spec: NoiseLiftHeadSpec) -> Tensor:
    value = torch.as_tensor(groups, dtype=torch.long).detach().cpu()
    if value.shape != (spec.latent_dim, spec.replicas):
        raise ValueError(
            f"physical groups must have shape [{spec.latent_dim},{spec.replicas}]"
        )
    flattened = sorted(int(item) for item in value.reshape(-1).tolist())
    if flattened != list(range(spec.physical_outputs)):
        raise ValueError("physical groups must partition every output channel exactly once")
    return value


def contiguous_physical_groups(spec: NoiseLiftHeadSpec) -> Tensor:
    return torch.arange(spec.physical_outputs, dtype=torch.long).reshape(
        spec.latent_dim, spec.replicas
    )


class NoiseLiftClassifier(nn.Module):
    """Tied population head plus a learned optical count decoder."""

    def __init__(
        self,
        num_classes: int,
        spec: NoiseLiftHeadSpec = NoiseLiftHeadSpec(),
        *,
        physical_groups: Tensor | None = None,
    ) -> None:
        super().__init__()
        spec.validate()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        self.spec = spec
        self.num_classes = int(num_classes)
        self.projection = nn.Linear(spec.input_dim, spec.latent_dim)
        self.center_code = nn.Parameter(torch.zeros(spec.latent_dim))
        self.decoder = nn.Linear(spec.latent_dim, self.num_classes)
        groups = (
            contiguous_physical_groups(spec)
            if physical_groups is None
            else validate_physical_groups(physical_groups, spec)
        )
        self.register_buffer("physical_groups", groups, persistent=True)

    @property
    def unique_trainable_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    @torch.no_grad()
    def initialize_from_differential_state(self, state: dict[str, Tensor]) -> None:
        required = (
            "head.projection.weight",
            "head.projection.bias",
            "center_code",
            "decoder.weight",
            "decoder.bias",
        )
        missing = [name for name in required if name not in state]
        if missing:
            raise KeyError(f"differential checkpoint is missing: {missing}")
        old_weight = state["decoder.weight"].to(self.decoder.weight)
        old_bias = state["decoder.bias"].to(self.decoder.bias)
        if old_weight.shape != self.decoder.weight.shape:
            raise ValueError("differential decoder dimensions differ from NoiseLift decoder")
        self.projection.weight.copy_(state["head.projection.weight"].to(self.projection.weight))
        self.projection.bias.copy_(state["head.projection.bias"].to(self.projection.bias))
        self.center_code.copy_(state["center_code"].to(self.center_code))
        # The optical decoder receives [c/R, 1-c/R] with weights [W,-W],
        # preserving W(2p-1)+b without a large class-dependent bias shift.
        self.decoder.weight.copy_(old_weight)
        self.decoder.bias.copy_(old_bias)

    def _quantized_latent_margin(
        self,
        pooled: Tensor,
        *,
        input_bits: int,
        activation_scale: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if pooled.ndim != 2 or pooled.shape[1] != self.spec.input_dim:
            raise ValueError(f"pooled feature must have shape [batch,{self.spec.input_dim}]")
        pooled_q, input_scale = fake_quant_uint_ste_with_scale(
            pooled,
            bits=input_bits,
            fixed_scale=activation_scale,
        )
        weight_q, bias_q, weight_scale = fake_quant_weight_bias_per_output_ste_with_scale(
            self.projection.weight.t().contiguous(),
            self.projection.bias,
            bits=input_bits,
        )
        decoded = F.linear(pooled_q, weight_q.t().contiguous(), bias_q)
        decode_scale = input_scale * weight_scale.reshape(1, -1)
        return decoded, decoded / decode_scale.clamp_min(1e-12), weight_scale

    def _quantized_decoder(self, counts: Tensor, *, input_bits: int) -> Tensor:
        if counts.ndim != 2 or counts.shape[1] != self.spec.latent_dim:
            raise ValueError(
                f"population counts must have shape [batch,{self.spec.latent_dim}]"
            )
        physical_values = self.materialized_decoder_input(counts)
        weight_q, bias_q, _ = fake_quant_weight_bias_per_output_ste_with_scale(
            self.materialized_decoder_weight_in_out(),
            self.decoder.bias,
            bits=input_bits,
        )
        return F.linear(physical_values, weight_q.t().contiguous(), bias_q)

    def expected_forward(
        self,
        pooled: Tensor,
        *,
        activation_scale: float,
        noise: ProbitNoiseModel,
        input_bits: int = 4,
    ) -> NoiseLiftForward:
        noise.validate()
        decoded, code_margin, weight_scale = self._quantized_latent_margin(
            pooled,
            input_bits=input_bits,
            activation_scale=activation_scale,
        )
        centered = code_margin - self.center_code.reshape(1, -1)
        normalized = centered / float(noise.code_sigma)
        shifted = normalized + float(noise.code_mean) / float(noise.code_sigma)
        probability = 0.5 * (1.0 + torch.erf(shifted / math.sqrt(2.0)))
        expected_count = probability * float(self.spec.replicas)
        scores = self._quantized_decoder(expected_count, input_bits=input_bits)
        return NoiseLiftForward(
            scores=scores,
            latent_decoded_margin=decoded,
            latent_code_margin=code_margin,
            centered_code_margin=centered,
            normalized_margin=normalized,
            firing_probability=probability,
            expected_count=expected_count,
            head_weight_scale=weight_scale,
        )

    def deterministic_one_bit_scores(
        self,
        pooled: Tensor,
        *,
        activation_scale: float,
        input_bits: int = 4,
    ) -> Tensor:
        _, code_margin, _ = self._quantized_latent_margin(
            pooled,
            input_bits=input_bits,
            activation_scale=activation_scale,
        )
        counts = (code_margin > self.center_code.reshape(1, -1)).to(pooled.dtype)
        counts = counts * float(self.spec.replicas)
        return self._quantized_decoder(counts, input_bits=input_bits)

    def stochastic_scores(
        self,
        pooled: Tensor,
        *,
        activation_scale: float,
        noise: ProbitNoiseModel,
        temporal_shots: int = 1,
        input_bits: int = 4,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        noise.validate()
        if temporal_shots <= 0:
            raise ValueError("temporal_shots must be positive")
        _, code_margin, _ = self._quantized_latent_margin(
            pooled,
            input_bits=input_bits,
            activation_scale=activation_scale,
        )
        accumulated = torch.zeros(
            pooled.shape[0], self.num_classes, dtype=pooled.dtype, device=pooled.device
        )
        for _ in range(temporal_shots):
            random = torch.randn(
                pooled.shape[0],
                self.spec.replicas,
                self.spec.latent_dim,
                dtype=pooled.dtype,
                device=pooled.device,
                generator=generator,
            )
            noisy_code = (
                code_margin[:, None, :]
                + float(noise.code_mean)
                + random * float(noise.code_sigma)
            )
            bits = noisy_code > self.center_code.reshape(1, 1, -1)
            counts = bits.to(pooled.dtype).sum(dim=1)
            accumulated += self._quantized_decoder(counts, input_bits=input_bits)
        return accumulated / float(temporal_shots)

    def materialized_head_weight_in_out(self) -> Tensor:
        base = self.projection.weight.t()
        physical = base.new_empty((self.spec.input_dim, self.spec.physical_outputs))
        for latent in range(self.spec.latent_dim):
            physical[:, self.physical_groups[latent]] = base[:, latent : latent + 1]
        return physical

    def materialized_head_bias(self) -> Tensor:
        if self.projection.bias is None:
            raise RuntimeError("NoiseLift projection requires a bias")
        physical = self.projection.bias.new_empty(self.spec.physical_outputs)
        for latent in range(self.spec.latent_dim):
            physical[self.physical_groups[latent]] = self.projection.bias[latent]
        return physical

    def materialized_threshold_codes(self) -> Tensor:
        physical = self.center_code.new_empty(self.spec.physical_outputs)
        for latent in range(self.spec.latent_dim):
            physical[self.physical_groups[latent]] = self.center_code[latent]
        return physical

    def materialized_decoder_input(self, counts: Tensor) -> Tensor:
        if counts.ndim != 2 or counts.shape[1] != self.spec.latent_dim:
            raise ValueError(
                f"population counts must have shape [batch,{self.spec.latent_dim}]"
            )
        probability = counts / float(self.spec.replicas)
        return torch.cat((probability, 1.0 - probability), dim=1)

    def materialized_decoder_weight_in_out(self) -> Tensor:
        base = self.decoder.weight.t()
        return torch.cat((base, -base), dim=0)


def physical_population_counts(
    physical_bits: Tensor,
    groups: Tensor,
) -> Tensor:
    if physical_bits.ndim != 2:
        raise ValueError("physical bits must have shape [batch,channels]")
    groups = torch.as_tensor(groups, dtype=torch.long, device=physical_bits.device)
    if groups.ndim != 2 or groups.numel() != physical_bits.shape[1]:
        raise ValueError("physical groups do not match the bit width")
    return physical_bits[:, groups].to(torch.float32).sum(dim=-1)


class CompiledNoiseLiftHead:
    def __init__(
        self,
        classifier: NoiseLiftClassifier,
        runner: LTSimMVMRunner,
        *,
        activation_scale: float | None = None,
        pad_to_native_tile: bool = False,
    ) -> None:
        self.classifier = classifier.eval()
        self.spec = classifier.spec
        self.runner = runner
        self.activation_scale = activation_scale
        self.cache: MVMCache = runner.build_cache(
            classifier.materialized_head_weight_in_out().detach(),
            classifier.materialized_head_bias().detach(),
            fold_bias=True,
            pad_input_to_multiple=8 if pad_to_native_tile else None,
            pad_output_to_multiple=2 if pad_to_native_tile else None,
        )

    @torch.no_grad()
    def __call__(self, pooled: Tensor) -> Tensor:
        return self.runner.linear_cached(
            pooled,
            self.cache,
            activation_scale=self.activation_scale,
        )


class CompiledNoiseLiftDecoder:
    def __init__(
        self,
        classifier: NoiseLiftClassifier,
        runner: LTSimMVMRunner,
        *,
        padded_outputs: int = 48,
        pad_to_native_tile: bool = False,
    ) -> None:
        if padded_outputs < classifier.num_classes:
            raise ValueError("padded output width is smaller than the class count")
        self.classifier = classifier.eval()
        self.runner = runner
        self.num_classes = classifier.num_classes
        self.count_dim = classifier.spec.latent_dim
        self.input_dim = 2 * self.count_dim
        weight = classifier.decoder.weight.detach().new_zeros(
            (self.input_dim, padded_outputs)
        )
        weight[:, : self.num_classes] = classifier.materialized_decoder_weight_in_out().detach()
        bias = classifier.decoder.bias.detach().new_zeros(padded_outputs)
        bias[: self.num_classes] = classifier.decoder.bias.detach()
        self.cache: MVMCache = runner.build_cache(
            weight,
            bias,
            fold_bias=True,
            pad_input_to_multiple=8 if pad_to_native_tile else None,
            pad_output_to_multiple=2 if pad_to_native_tile else None,
        )

    @torch.no_grad()
    def __call__(self, counts: Tensor) -> Tensor:
        if counts.ndim != 2 or counts.shape[1] != self.count_dim:
            raise ValueError(f"counts must have shape [batch,{self.count_dim}]")
        if torch.any(counts < 0.0) or torch.any(counts > self.classifier.spec.replicas):
            raise ValueError("population count is outside [0,R]")
        physical_values = self.classifier.materialized_decoder_input(counts)
        scores = self.runner.linear_cached(
            physical_values,
            self.cache,
            activation_scale=1.0 / float(self.classifier.spec.replicas),
        )
        return scores[:, : self.num_classes]


def decoded_population_thresholds(
    classifier: NoiseLiftClassifier,
    compiled_head: CompiledNoiseLiftHead,
    *,
    activation_scale: float,
    static_offset: Tensor | None = None,
) -> Tensor:
    if activation_scale <= 0.0:
        raise ValueError("activation_scale must be positive")
    codes = classifier.materialized_threshold_codes().detach().to(torch.float32).cpu()
    weight_scale = torch.as_tensor(compiled_head.cache.weight_scale, dtype=torch.float32)
    thresholds = codes * (float(activation_scale) * weight_scale)
    if static_offset is not None:
        if static_offset.numel() != thresholds.numel():
            raise ValueError("static offset width differs from threshold width")
        thresholds = thresholds + static_offset.detach().to(torch.float32).cpu()
    return thresholds


def noise_lift_classification_loss(
    output: NoiseLiftForward,
    labels: Tensor,
    *,
    lambda_window: float = 0.05,
    lambda_balance: float = 0.001,
    window_min: float = 0.20,
    window_max: float = 1.75,
) -> NoiseLiftLoss:
    if lambda_window < 0 or lambda_balance < 0:
        raise ValueError("regularization weights must be nonnegative")
    if window_min < 0 or window_max <= window_min:
        raise ValueError("invalid operating window")
    classification = F.cross_entropy(output.scores, labels)
    magnitude = output.normalized_margin.abs()
    window = (
        F.relu(magnitude - float(window_max)).square()
        + F.relu(float(window_min) - magnitude).square()
    ).mean()
    balance = (output.firing_probability.mean(dim=0) - 0.5).square().mean()
    total = classification + float(lambda_window) * window + float(lambda_balance) * balance
    return NoiseLiftLoss(
        total=total,
        classification=classification,
        operating_window=window,
        probability_balance=balance,
    )
