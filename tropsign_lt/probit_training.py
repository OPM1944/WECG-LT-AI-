"""Strict-QAT training primitives for a head-only differential probit model."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .ltsim_layers import LTSimMVMRunner, MVMCache
from .qat import (
    fake_quant_uint_ste_with_scale,
    fake_quant_weight_bias_per_output_ste_with_scale,
)
from .stochastic_probit import (
    CompiledDifferentialStochasticHead,
    DifferentialHeadSpec,
    DifferentialStochasticHead,
)


@dataclass(frozen=True)
class ProbitNoiseModel:
    """Empirical additive noise in LTsim output-code units."""

    code_sigma: float = 6.0
    code_mean: float = 0.0
    source: str = "head_only_native_residual"

    def validate(self) -> None:
        if self.code_sigma <= 0.0:
            raise ValueError("code_sigma must be positive")


@dataclass(frozen=True)
class ProbitForward:
    scores: Tensor
    latent_decoded_margin: Tensor
    latent_code_margin: Tensor
    centered_code_margin: Tensor
    normalized_margin: Tensor
    firing_probability: Tensor
    expected_rate: Tensor
    head_weight_scale: Tensor


@dataclass(frozen=True)
class ProbitLoss:
    total: Tensor
    classification: Tensor
    operating_window: Tensor
    rate_balance: Tensor
    target_code: Tensor


class DifferentialProbitClassifier(nn.Module):
    """Tied differential optical head plus a tied optical class decoder.

    ``center_code`` is a comparator threshold in output-code units.  It is a
    scalar readout parameter per latent, not an electrical matrix operation.
    Positive outputs use ``+center_code`` and negative outputs use
    ``-center_code`` so their expected rates remain antisymmetric.
    """

    def __init__(
        self,
        num_classes: int,
        spec: DifferentialHeadSpec = DifferentialHeadSpec(),
    ) -> None:
        super().__init__()
        spec.validate()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        self.spec = spec
        self.num_classes = int(num_classes)
        self.head = DifferentialStochasticHead(spec)
        self.center_code = nn.Parameter(torch.zeros(spec.latent_dim))
        self.decoder = nn.Linear(spec.latent_dim, self.num_classes)

    @property
    def unique_trainable_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def initialize_from_code_head(
        self,
        source_head: nn.Linear,
        codebook: Tensor,
        *,
        columns: Tensor | None = None,
    ) -> Tensor:
        """Warm-start latent projections and decoder from selected hard-code columns."""

        if source_head.in_features != self.spec.input_dim:
            raise ValueError("source head input width differs from differential head")
        if codebook.ndim != 2 or codebook.shape[0] != self.num_classes:
            raise ValueError("codebook class dimension differs from classifier")
        if columns is None:
            columns = torch.arange(self.spec.latent_dim)
        columns = columns.to(torch.long).reshape(-1)
        if columns.numel() != self.spec.latent_dim:
            raise ValueError("one source code column is required per latent")
        if torch.any(columns < 0) or torch.any(columns >= source_head.out_features):
            raise ValueError("source code column lies outside the source head")
        with torch.no_grad():
            self.head.projection.weight.copy_(source_head.weight[columns])
            self.head.projection.bias.copy_(source_head.bias[columns])
            signs = 2.0 * codebook[:, columns].to(self.decoder.weight) - 1.0
            self.decoder.weight.copy_(signs / float(self.spec.latent_dim))
            self.decoder.bias.zero_()
            self.center_code.zero_()
        return columns.detach().cpu()

    def _quantized_latent_margin(
        self,
        pooled: Tensor,
        *,
        input_bits: int,
        activation_scale: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        pooled_q, input_scale = fake_quant_uint_ste_with_scale(
            pooled,
            bits=input_bits,
            fixed_scale=activation_scale,
        )
        weight_q, bias_q, weight_scale = fake_quant_weight_bias_per_output_ste_with_scale(
            self.head.projection.weight.t().contiguous(),
            self.head.projection.bias,
            bits=input_bits,
        )
        decoded = F.linear(pooled_q, weight_q.t().contiguous(), bias_q)
        decode_scale = input_scale * weight_scale.reshape(1, -1)
        code_margin = decoded / decode_scale.clamp_min(1e-12)
        return decoded, code_margin, weight_scale

    @torch.no_grad()
    def calibrate_center_code(
        self,
        pooled: Tensor,
        *,
        activation_scale: float,
        input_bits: int = 4,
    ) -> Tensor:
        """Initialize comparator centers to the training-feature medians."""

        _, code_margin, _ = self._quantized_latent_margin(
            pooled,
            input_bits=input_bits,
            activation_scale=activation_scale,
        )
        centers = code_margin.median(dim=0).values
        self.center_code.copy_(centers)
        return centers.detach().clone()

    def _quantized_physical_decoder(
        self,
        physical_values: Tensor,
        *,
        input_bits: int,
    ) -> Tensor:
        if physical_values.ndim != 2 or physical_values.shape[1] != self.spec.physical_outputs:
            raise ValueError(
                f"physical decoder values must have shape [batch,{self.spec.physical_outputs}]"
            )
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
    ) -> ProbitForward:
        noise.validate()
        decoded, code_margin, weight_scale = self._quantized_latent_margin(
            pooled,
            input_bits=input_bits,
            activation_scale=activation_scale,
        )
        centered = code_margin - self.center_code.reshape(1, -1)
        normalized = centered / float(noise.code_sigma)
        plus_normalized = normalized + float(noise.code_mean) / float(noise.code_sigma)
        minus_normalized = -normalized + float(noise.code_mean) / float(noise.code_sigma)
        probability = 0.5 * (1.0 + torch.erf(plus_normalized / math.sqrt(2.0)))
        minus_probability = 0.5 * (1.0 + torch.erf(minus_normalized / math.sqrt(2.0)))
        rate = probability - minus_probability
        physical_probability = torch.cat(
            (
                torch.cat([probability] * self.spec.replicas, dim=1),
                torch.cat([minus_probability] * self.spec.replicas, dim=1),
            ),
            dim=1,
        )
        scores = self._quantized_physical_decoder(
            physical_probability,
            input_bits=input_bits,
        )
        return ProbitForward(
            scores=scores,
            latent_decoded_margin=decoded,
            latent_code_margin=code_margin,
            centered_code_margin=centered,
            normalized_margin=normalized,
            firing_probability=probability,
            expected_rate=rate,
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
        plus = code_margin >= self.center_code.reshape(1, -1)
        minus = -code_margin >= -self.center_code.reshape(1, -1)
        physical_bits = torch.cat(
            (
                torch.cat([plus] * self.spec.replicas, dim=1),
                torch.cat([minus] * self.spec.replicas, dim=1),
            ),
            dim=1,
        ).to(pooled.dtype)
        return self._quantized_physical_decoder(physical_bits, input_bits=input_bits)

    def stochastic_scores(
        self,
        pooled: Tensor,
        *,
        activation_scale: float,
        noise: ProbitNoiseModel,
        temporal_shots: int,
        input_bits: int = 4,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Matched-Gaussian score accumulation for finite spatial/time samples."""

        noise.validate()
        if temporal_shots <= 0:
            raise ValueError("temporal_shots must be positive")
        _, code_margin, _ = self._quantized_latent_margin(
            pooled,
            input_bits=input_bits,
            activation_scale=activation_scale,
        )
        center = self.center_code.reshape(1, 1, -1)
        accumulated = torch.zeros(
            pooled.shape[0], self.num_classes, dtype=pooled.dtype, device=pooled.device
        )
        for _ in range(temporal_shots):
            shape = (pooled.shape[0], self.spec.replicas, self.spec.latent_dim)
            plus_noise = torch.randn(shape, dtype=pooled.dtype, device=pooled.device, generator=generator)
            minus_noise = torch.randn(shape, dtype=pooled.dtype, device=pooled.device, generator=generator)
            plus_code = code_margin[:, None, :] + float(noise.code_mean)
            minus_code = -code_margin[:, None, :] + float(noise.code_mean)
            plus = plus_code + plus_noise * float(noise.code_sigma) > center
            minus = minus_code + minus_noise * float(noise.code_sigma) > -center
            physical_bits = torch.cat(
                (plus.reshape(pooled.shape[0], -1), minus.reshape(pooled.shape[0], -1)),
                dim=1,
            ).to(pooled.dtype)
            accumulated += self._quantized_physical_decoder(
                physical_bits,
                input_bits=input_bits,
            )
        return accumulated / float(temporal_shots)

    def materialized_decoder_weight_in_out(self) -> Tensor:
        """Return ``64 -> classes`` tied physical decoder weights."""

        base = self.decoder.weight.t() / float(self.spec.replicas)
        positive = torch.cat([base] * self.spec.replicas, dim=0)
        negative = torch.cat([-base] * self.spec.replicas, dim=0)
        return torch.cat((positive, negative), dim=0)

    def materialized_threshold_codes(self) -> Tensor:
        positive = torch.cat([self.center_code] * self.spec.replicas, dim=0)
        negative = torch.cat([-self.center_code] * self.spec.replicas, dim=0)
        return torch.cat((positive, negative), dim=0)


class CompiledDifferentialOpticalDecoder:
    """Materialize the tied ``64 -> classes`` decoder as one LTsim MVM."""

    def __init__(
        self,
        classifier: DifferentialProbitClassifier,
        runner: LTSimMVMRunner,
        *,
        padded_outputs: int = 48,
        pad_to_native_tile: bool = False,
    ) -> None:
        if padded_outputs < classifier.num_classes:
            raise ValueError("padded decoder width is smaller than the class count")
        self.classifier = classifier.eval()
        self.runner = runner
        self.num_classes = classifier.num_classes
        self.input_dim = classifier.spec.physical_outputs
        self.padded_outputs = int(padded_outputs)
        base_weight = classifier.materialized_decoder_weight_in_out().detach()
        weight = base_weight.new_zeros((self.input_dim, self.padded_outputs))
        weight[:, : self.num_classes] = base_weight
        bias = classifier.decoder.bias.detach().new_zeros(self.padded_outputs)
        bias[: self.num_classes] = classifier.decoder.bias.detach()
        self.cache: MVMCache = runner.build_cache(
            weight,
            bias,
            fold_bias=True,
            pad_input_to_multiple=8 if pad_to_native_tile else None,
            pad_output_to_multiple=2 if pad_to_native_tile else None,
        )
        self.activation_scale = 1.0 / float((1 << runner.input_bits) - 1)

    @torch.no_grad()
    def __call__(self, physical_bits: Tensor) -> Tensor:
        if physical_bits.ndim != 2 or physical_bits.shape[1] != self.input_dim:
            raise ValueError(f"physical bits must have shape [batch,{self.input_dim}]")
        if torch.any(physical_bits < 0.0) or torch.any(physical_bits > 1.0):
            raise ValueError("physical decoder inputs must lie in [0,1]")
        scores = self.runner.linear_cached(
            physical_bits,
            self.cache,
            activation_scale=self.activation_scale,
        )
        return scores[:, : self.num_classes]


def decoded_physical_thresholds(
    classifier: DifferentialProbitClassifier,
    compiled_head: CompiledDifferentialStochasticHead,
    *,
    activation_scale: float,
    static_offset: Tensor | None = None,
) -> Tensor:
    """Convert comparator centers from output-code units to decoded LTsim units."""

    if activation_scale <= 0.0:
        raise ValueError("activation_scale must be positive")
    codes = classifier.materialized_threshold_codes().detach().to(torch.float32)
    weight_scale = torch.as_tensor(compiled_head.cache.weight_scale, dtype=torch.float32)
    if weight_scale.numel() != codes.numel():
        raise ValueError("compiled physical head scale width differs from threshold width")
    thresholds = codes.cpu() * (float(activation_scale) * weight_scale.cpu())
    if static_offset is not None:
        if static_offset.numel() != thresholds.numel():
            raise ValueError("static offset width differs from threshold width")
        thresholds = thresholds + static_offset.detach().to(torch.float32).cpu()
    return thresholds


def probit_classification_loss(
    output: ProbitForward,
    labels: Tensor,
    *,
    lambda_window: float = 0.05,
    lambda_balance: float = 0.01,
    window_min: float = 0.20,
    window_max: float = 1.75,
    target_signs: Tensor | None = None,
    lambda_target: float = 0.0,
    target_abs_z: float = 1.0,
) -> ProbitLoss:
    if lambda_window < 0.0 or lambda_balance < 0.0 or lambda_target < 0.0:
        raise ValueError("regularization weights must be nonnegative")
    if window_min < 0.0 or window_max <= window_min:
        raise ValueError("invalid operating window")
    if target_abs_z <= 0.0:
        raise ValueError("target_abs_z must be positive")
    classification = F.cross_entropy(output.scores, labels)
    magnitude = output.normalized_margin.abs()
    window = (
        F.relu(magnitude - float(window_max)).square()
        + F.relu(float(window_min) - magnitude).square()
    ).mean()
    balance = output.expected_rate.mean(dim=0).square().mean()
    if target_signs is None:
        target_code = output.scores.new_zeros(())
    else:
        if target_signs.shape != output.normalized_margin.shape:
            raise ValueError("target_signs must match normalized latent margins")
        target = target_signs.to(output.normalized_margin) * float(target_abs_z)
        target_code = F.smooth_l1_loss(output.normalized_margin, target)
    total = (
        classification
        + float(lambda_window) * window
        + float(lambda_balance) * balance
        + float(lambda_target) * target_code
    )
    return ProbitLoss(
        total=total,
        classification=classification,
        operating_window=window,
        rate_balance=balance,
        target_code=target_code,
    )
