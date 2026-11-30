"""Fixed-shot traces and validation-only adaptive policy fitting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Protocol

import torch
from torch import Tensor

from .codebook import build_decoder_weight_in_out
from .decoder_aggregation import validate_decoder_aggregation
from .electric_noise import TorchLTSimNoiseConfig
from .metrics import binary_auroc
from .noise_code_evaluation import fpr_at_tpr95, macro_f1
from .qat import forward_tile_strict_qat, quantized_linear_ste
from .tile_code_net import TileCodeNet


class CodeModel(Protocol):
    def __call__(self, x: Tensor) -> Tensor: ...


class CodeDecoder(Protocol):
    code_bits: int
    num_classes: int

    def __call__(self, probabilities: Tensor) -> Tensor: ...

    def decode_counts(self, bit_counts: Tensor, shots: int) -> Tensor: ...


class StrictQATCodeModel:
    """GPU surrogate for repeated LTsim trunk/code-head observations."""

    def __init__(
        self,
        model: TileCodeNet,
        *,
        activation_scales: dict[str, float],
        input_bits: int,
        noise_config: TorchLTSimNoiseConfig | None,
    ) -> None:
        self.model = model
        self.activation_scales = dict(activation_scales)
        self.input_bits = int(input_bits)
        self.noise_config = noise_config

    def __call__(self, x: Tensor) -> Tensor:
        return forward_tile_strict_qat(
            self.model,
            x,
            activation_scales=self.activation_scales,
            input_bits=self.input_bits,
            noise_config=self.noise_config,
            noise_training=False,
        )


class StrictQATOpticalDecoder:
    """Quantized fixed decoder surrogate, including optional output-code noise."""

    def __init__(
        self,
        codebook: Tensor,
        *,
        input_bits: int,
        noise_config: TorchLTSimNoiseConfig | None,
        padded_outputs: int = 48,
    ) -> None:
        self.code_bits = int(codebook.shape[1])
        self.num_classes = int(codebook.shape[0])
        weight_in_out = build_decoder_weight_in_out(codebook, padded_outputs=padded_outputs)
        self.weight_out_in = weight_in_out.t().contiguous()
        self.bias = torch.zeros(padded_outputs, dtype=torch.float32)
        self.input_bits = int(input_bits)
        self.noise_config = noise_config

    def to(self, device: torch.device) -> "StrictQATOpticalDecoder":
        self.weight_out_in = self.weight_out_in.to(device)
        self.bias = self.bias.to(device)
        return self

    def __call__(self, probabilities: Tensor) -> Tensor:
        decoder_input = torch.cat((probabilities, 1.0 - probabilities), dim=1)
        scores = quantized_linear_ste(
            decoder_input,
            self.weight_out_in,
            self.bias,
            input_bits=self.input_bits,
            noise_config=self.noise_config,
            noise_training=False,
            fixed_activation_scale=1.0 / float((1 << self.input_bits) - 1),
        )
        return scores[:, : self.num_classes]

    def decode_counts(self, bit_counts: Tensor, shots: int) -> Tensor:
        qmax = (1 << self.input_bits) - 1
        if shots <= 0 or shots > qmax:
            raise ValueError(f"shots must lie in [1,{qmax}] for exact integer decoding")
        if bit_counts.ndim != 2 or bit_counts.shape[1] != self.code_bits:
            raise ValueError(f"bit_counts must have shape [batch,{self.code_bits}]")
        if torch.any(bit_counts < 0.0) or torch.any(bit_counts > float(shots)):
            raise ValueError("bit counts must lie in [0,shots]")
        decoder_input = torch.cat((bit_counts, float(shots) - bit_counts), dim=1)
        scores = quantized_linear_ste(
            decoder_input,
            self.weight_out_in,
            self.bias,
            input_bits=self.input_bits,
            noise_config=self.noise_config,
            noise_training=False,
            fixed_activation_scale=1.0,
        )
        return scores[:, : self.num_classes]


@dataclass(frozen=True)
class ShotTrace:
    targets: Tensor
    predictions: dict[int, Tensor]
    matches: dict[int, Tensor]
    margins: dict[int, Tensor]


@dataclass(frozen=True)
class AdaptivePolicy:
    first_margin: float
    first_match: float
    second_margin: float
    second_match: float
    first_shot: int = 1
    second_shot: int = 2
    final_shot: int = 4


@dataclass(frozen=True)
class AdaptiveResult:
    predictions: Tensor
    matches: Tensor
    margins: Tensor
    shots: Tensor


@dataclass(frozen=True)
class PolicyFit:
    policy: AdaptivePolicy
    fixed_accuracy: float
    target_accuracy: float
    target_average_shots: float
    validation_accuracy: float
    validation_average_shots: float
    gate_passed: bool


@torch.no_grad()
def collect_shot_trace(
    model: CodeModel,
    decoder: CodeDecoder,
    loader: Iterable[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
    bit_thresholds: Tensor,
    checkpoints: tuple[int, ...] = (1, 2, 4, 8),
    beta_alpha: float = 0.5,
    decoder_aggregation: str = "per_shot_scores",
    progress: Callable[[int], None] | None = None,
) -> ShotTrace:
    if not checkpoints or tuple(sorted(set(checkpoints))) != checkpoints:
        raise ValueError("checkpoints must be strictly increasing")
    if beta_alpha <= 0.0:
        raise ValueError("beta_alpha must be positive")
    decoder_aggregation = validate_decoder_aggregation(decoder_aggregation)
    thresholds = bit_thresholds.to(device=device, dtype=torch.float32).reshape(1, -1)
    if thresholds.shape[1] != decoder.code_bits:
        raise ValueError("bit-threshold width does not match the decoder")
    targets: list[Tensor] = []
    predictions: dict[int, list[Tensor]] = {shot: [] for shot in checkpoints}
    matches: dict[int, list[Tensor]] = {shot: [] for shot in checkpoints}
    margins: dict[int, list[Tensor]] = {shot: [] for shot in checkpoints}

    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        counts = torch.zeros((images.shape[0], decoder.code_bits), dtype=torch.float32, device=device)
        accumulated_scores = torch.zeros(
            (images.shape[0], decoder.num_classes),
            dtype=torch.float32,
            device=device,
        )
        checkpoint_set = set(checkpoints)
        for shot in range(1, checkpoints[-1] + 1):
            logits = model(images)
            bits = (logits > thresholds).to(torch.float32)
            counts += bits
            if decoder_aggregation == "per_shot_scores":
                # Keep every optical-decoder invocation at the same [0,1]
                # full-scale input. This makes repeated identical codewords
                # additive even when native LTsim is not amplitude-homogeneous.
                accumulated_scores += decoder(bits)
            if shot not in checkpoint_set:
                continue
            if decoder_aggregation == "per_shot_scores":
                scores = accumulated_scores / float(decoder.code_bits * shot)
            else:
                # Legacy/control path: exact integer counts, but amplitudes
                # grow with T and may expose native decoder non-homogeneity.
                scores = decoder.decode_counts(counts, shot) / float(decoder.code_bits * shot)
            top_values, top_indices = torch.topk(scores, k=2, dim=1)
            predictions[shot].append(top_indices[:, 0].cpu())
            matches[shot].append(top_values[:, 0].cpu())
            margins[shot].append((top_values[:, 0] - top_values[:, 1]).cpu())
        targets.append(labels.to(torch.long).cpu())
        if progress is not None:
            progress(batch_index)

    return ShotTrace(
        targets=torch.cat(targets),
        predictions={shot: torch.cat(parts) for shot, parts in predictions.items()},
        matches={shot: torch.cat(parts) for shot, parts in matches.items()},
        margins={shot: torch.cat(parts) for shot, parts in margins.items()},
    )


def fixed_summary(trace: ShotTrace, *, shot: int, num_classes: int) -> dict[str, float]:
    predictions = trace.predictions[shot]
    targets = trace.targets
    return {
        "samples": float(targets.numel()),
        "top1": float((predictions == targets).to(torch.float32).mean().item()),
        "macro_f1": macro_f1(predictions, targets, num_classes),
        "average_shots": float(shot),
        "p95_shots": float(shot),
    }


def concatenate_shot_traces(traces: list[ShotTrace]) -> ShotTrace:
    if not traces:
        raise ValueError("at least one shot trace is required")
    checkpoints = set(traces[0].predictions)
    for trace in traces[1:]:
        if set(trace.predictions) != checkpoints:
            raise ValueError("all traces must contain the same checkpoints")
    return ShotTrace(
        targets=torch.cat([trace.targets for trace in traces]),
        predictions={shot: torch.cat([trace.predictions[shot] for trace in traces]) for shot in checkpoints},
        matches={shot: torch.cat([trace.matches[shot] for trace in traces]) for shot in checkpoints},
        margins={shot: torch.cat([trace.margins[shot] for trace in traces]) for shot in checkpoints},
    )


def fixed_ood_summary(known: ShotTrace, unknown: ShotTrace, *, shot: int) -> dict[str, float]:
    known_scores = 1.0 - known.matches[shot]
    unknown_scores = 1.0 - unknown.matches[shot]
    scores = torch.cat((known_scores, unknown_scores))
    labels = torch.cat(
        (
            torch.zeros_like(known_scores, dtype=torch.long),
            torch.ones_like(unknown_scores, dtype=torch.long),
        )
    )
    return {
        "known_samples": float(known_scores.numel()),
        "unknown_samples": float(unknown_scores.numel()),
        "auroc": binary_auroc(scores, labels),
        "fpr_at_95_tpr": fpr_at_tpr95(known_scores, unknown_scores),
    }


def apply_adaptive_policy(trace: ShotTrace, policy: AdaptivePolicy) -> AdaptiveResult:
    for shot in (policy.first_shot, policy.second_shot, policy.final_shot):
        if shot not in trace.predictions:
            raise ValueError(f"trace does not contain shot {shot}")
    first_stop = (
        (trace.margins[policy.first_shot] >= policy.first_margin)
        & (trace.matches[policy.first_shot] >= policy.first_match)
    )
    second_stop = (~first_stop) & (
        (trace.margins[policy.second_shot] >= policy.second_margin)
        & (trace.matches[policy.second_shot] >= policy.second_match)
    )
    final = torch.full_like(trace.targets, policy.final_shot, dtype=torch.long)
    shots = torch.where(
        first_stop,
        torch.full_like(final, policy.first_shot),
        torch.where(second_stop, torch.full_like(final, policy.second_shot), final),
    )
    predictions = torch.where(
        first_stop,
        trace.predictions[policy.first_shot],
        torch.where(second_stop, trace.predictions[policy.second_shot], trace.predictions[policy.final_shot]),
    )
    matches = torch.where(
        first_stop,
        trace.matches[policy.first_shot],
        torch.where(second_stop, trace.matches[policy.second_shot], trace.matches[policy.final_shot]),
    )
    margins = torch.where(
        first_stop,
        trace.margins[policy.first_shot],
        torch.where(second_stop, trace.margins[policy.second_shot], trace.margins[policy.final_shot]),
    )
    return AdaptiveResult(predictions=predictions, matches=matches, margins=margins, shots=shots)


def summarize_adaptive(result: AdaptiveResult, targets: Tensor, *, num_classes: int) -> dict[str, float]:
    return {
        "samples": float(targets.numel()),
        "top1": float((result.predictions == targets).to(torch.float32).mean().item()),
        "macro_f1": macro_f1(result.predictions, targets, num_classes),
        "average_shots": float(result.shots.to(torch.float32).mean().item()),
        "p95_shots": float(torch.quantile(result.shots.to(torch.float32), 0.95).item()),
        "one_shot_fraction": float((result.shots == 1).to(torch.float32).mean().item()),
        "two_shot_fraction": float((result.shots == 2).to(torch.float32).mean().item()),
        "four_shot_fraction": float((result.shots == 4).to(torch.float32).mean().item()),
    }


def adaptive_ood_summary(known: AdaptiveResult, unknown: AdaptiveResult) -> dict[str, float]:
    known_scores = 1.0 - known.matches
    unknown_scores = 1.0 - unknown.matches
    scores = torch.cat((known_scores, unknown_scores))
    labels = torch.cat(
        (
            torch.zeros_like(known_scores, dtype=torch.long),
            torch.ones_like(unknown_scores, dtype=torch.long),
        )
    )
    return {
        "known_samples": float(known_scores.numel()),
        "unknown_samples": float(unknown_scores.numel()),
        "auroc": binary_auroc(scores, labels),
        "fpr_at_95_tpr": fpr_at_tpr95(known_scores, unknown_scores),
    }


def _threshold_candidates(values: Tensor) -> list[float]:
    quantiles = torch.tensor((0.0, 0.25, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98, 1.0))
    candidates = {float(value) for value in torch.quantile(values.to(torch.float32), quantiles).tolist()}
    candidates.add(float("inf"))
    return sorted(candidates)


def fit_adaptive_policy(
    trace: ShotTrace,
    *,
    fixed_shot: int = 4,
    maximum_accuracy_drop: float = 0.005,
    minimum_shot_reduction: float = 0.30,
) -> PolicyFit:
    if fixed_shot != 4:
        raise ValueError("the audited adaptive policy currently targets fixed four-shot decoding")
    if not 0.0 <= maximum_accuracy_drop < 1.0:
        raise ValueError("maximum_accuracy_drop must lie in [0,1)")
    if not 0.0 <= minimum_shot_reduction < 1.0:
        raise ValueError("minimum_shot_reduction must lie in [0,1)")
    fixed_accuracy = float(
        (trace.predictions[fixed_shot] == trace.targets).to(torch.float32).mean().item()
    )
    target_accuracy = fixed_accuracy - maximum_accuracy_drop
    target_average_shots = fixed_shot * (1.0 - minimum_shot_reduction)
    first_masks = []
    second_masks = []
    for margin in _threshold_candidates(trace.margins[1]):
        for match in _threshold_candidates(trace.matches[1]):
            first_masks.append((margin, match, (trace.margins[1] >= margin) & (trace.matches[1] >= match)))
    for margin in _threshold_candidates(trace.margins[2]):
        for match in _threshold_candidates(trace.matches[2]):
            second_masks.append((margin, match, (trace.margins[2] >= margin) & (trace.matches[2] >= match)))

    best_feasible: tuple[tuple[float, float], AdaptivePolicy, float, float] | None = None
    best_fallback: tuple[tuple[float, float, float], AdaptivePolicy, float, float] | None = None
    for first_margin, first_match, first_stop in first_masks:
        for second_margin, second_match, raw_second_stop in second_masks:
            second_stop = (~first_stop) & raw_second_stop
            predictions = torch.where(
                first_stop,
                trace.predictions[1],
                torch.where(second_stop, trace.predictions[2], trace.predictions[4]),
            )
            accuracy = float((predictions == trace.targets).to(torch.float32).mean().item())
            average_shots = float(
                torch.where(
                    first_stop,
                    torch.ones_like(trace.targets),
                    torch.where(second_stop, torch.full_like(trace.targets, 2), torch.full_like(trace.targets, 4)),
                )
                .to(torch.float32)
                .mean()
                .item()
            )
            policy = AdaptivePolicy(first_margin, first_match, second_margin, second_match)
            if accuracy >= target_accuracy and average_shots <= target_average_shots:
                # Generalization is more fragile than a few tenths of a shot.
                # Within the explicit shot budget, choose the most accurate
                # validation policy first and only then prefer fewer shots.
                key = (-accuracy, average_shots)
                if best_feasible is None or key < best_feasible[0]:
                    best_feasible = (key, policy, accuracy, average_shots)
            fallback_key = (
                max(0.0, target_accuracy - accuracy),
                max(0.0, average_shots - target_average_shots),
                average_shots,
            )
            if best_fallback is None or fallback_key < best_fallback[0]:
                best_fallback = (fallback_key, policy, accuracy, average_shots)

    selected = best_feasible if best_feasible is not None else best_fallback
    if selected is None:
        raise RuntimeError("adaptive threshold search produced no candidates")
    _, policy, accuracy, average_shots = selected
    return PolicyFit(
        policy=policy,
        fixed_accuracy=fixed_accuracy,
        target_accuracy=target_accuracy,
        target_average_shots=target_average_shots,
        validation_accuracy=accuracy,
        validation_average_shots=average_shots,
        gate_passed=best_feasible is not None,
    )


def policy_fit_dict(fit: PolicyFit) -> dict[str, object]:
    payload = asdict(fit)
    payload["policy"] = asdict(fit.policy)
    return payload
