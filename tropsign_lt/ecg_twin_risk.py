"""Risk objectives for one-shot ECG inference under the Gazelle twin.

Training may draw several full-chain twin observations, but deployment remains
one patient and one native LTsim shot.  The objectives below therefore improve
the distribution of one-shot margins; they never average logits at inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class TwinRiskLoss:
    total: Tensor
    expected_logistic: Tensor
    lower_tail_hinge: Tensor
    soft_worst_margin: Tensor
    mean_signed_margin: Tensor
    std_signed_margin: Tensor


def _normalized_weighted_mean(value: Tensor, sample_weight: Tensor | None) -> Tensor:
    """Return a batch mean whose scale is stable across class weighting."""

    if value.ndim != 1:
        raise ValueError("weighted values must have shape [B]")
    if sample_weight is None:
        return value.mean()
    weight = sample_weight.to(device=value.device, dtype=value.dtype).reshape(-1)
    if weight.shape != value.shape:
        raise ValueError("sample weights and values must have the same batch size")
    if bool((weight < 0).any()):
        raise ValueError("sample weights must be nonnegative")
    denominator = weight.sum().clamp_min(torch.finfo(value.dtype).eps)
    return (value * weight).sum() / denominator


def binary_class_weights(
    target: Tensor,
    *,
    positive_weight: float = 1.0,
) -> Tensor:
    """Build per-patient weights without changing the deployment decision."""

    if positive_weight <= 0.0:
        raise ValueError("positive_weight must be positive")
    target = target.reshape(-1)
    return torch.where(
        target > 0,
        torch.full_like(target, float(positive_weight), dtype=torch.float32),
        torch.ones_like(target, dtype=torch.float32),
    )


def signed_threshold_margin(
    margins: Tensor,
    target: Tensor,
    *,
    threshold: float,
) -> Tensor:
    """Return positive values exactly when a binary decision is correct."""

    if margins.ndim not in (1, 2):
        raise ValueError("margins must have shape [B] or [shots,B]")
    target = target.to(device=margins.device, dtype=margins.dtype).reshape(-1)
    if margins.shape[-1] != target.numel():
        raise ValueError("margin batch dimension and targets differ")
    sign = target.mul(2.0).sub(1.0)
    return (margins - float(threshold)) * sign


def twin_distribution_risk_loss(
    margins: Tensor,
    target: Tensor,
    *,
    threshold: float,
    required_margin: float = 0.5,
    softmin_temperature: float = 0.25,
    expected_weight: float = 1.0,
    tail_weight: float = 1.0,
    sample_weight: Tensor | None = None,
) -> TwinRiskLoss:
    """Penalize expected error and the lower tail of one-shot physical margins.

    ``margins`` contains independent full-chain twin observations with shape
    ``[shots, batch]``.  The normalized soft minimum equals the common margin
    when every observation is identical, while smoothly approaching the worst
    observation as the temperature decreases.
    """

    if margins.ndim != 2 or margins.shape[0] < 2:
        raise ValueError("distribution risk requires at least two twin shots")
    if softmin_temperature <= 0.0:
        raise ValueError("softmin_temperature must be positive")
    if expected_weight < 0.0 or tail_weight < 0.0:
        raise ValueError("risk weights must be nonnegative")
    signed = signed_threshold_margin(margins, target, threshold=threshold)
    expected_per_sample = F.softplus(-signed).mean(dim=0)
    expected = _normalized_weighted_mean(expected_per_sample, sample_weight)
    shots = int(signed.shape[0])
    temperature = float(softmin_temperature)
    soft_worst = -temperature * (
        torch.logsumexp(-signed / temperature, dim=0)
        - torch.log(torch.as_tensor(float(shots), device=signed.device))
    )
    tail_per_sample = F.softplus(
        (float(required_margin) - soft_worst) / temperature
    ).mul(temperature)
    tail = _normalized_weighted_mean(tail_per_sample, sample_weight)
    total = float(expected_weight) * expected + float(tail_weight) * tail
    return TwinRiskLoss(
        total=total,
        expected_logistic=expected,
        lower_tail_hinge=tail,
        soft_worst_margin=soft_worst.mean(),
        mean_signed_margin=signed.mean(),
        std_signed_margin=signed.std(dim=0, unbiased=False).mean(),
    )


def source_correct_margin_guard(
    candidate_margin: Tensor,
    source_margin: Tensor,
    target: Tensor,
    *,
    threshold: float,
    allowed_drop: float = 0.0,
) -> Tensor:
    """One-sided guard for examples already correct in the frozen source.

    Unlike symmetric logit anchoring, this permits the candidate to increase a
    safe margin.  It only penalizes reductions larger than ``allowed_drop``.
    """

    if allowed_drop < 0.0:
        raise ValueError("allowed_drop must be nonnegative")
    candidate = signed_threshold_margin(
        candidate_margin.reshape(-1), target, threshold=threshold
    )
    source = signed_threshold_margin(
        source_margin.detach().reshape(-1), target, threshold=threshold
    )
    mask = source > 0.0
    if not bool(mask.any()):
        return candidate.sum() * 0.0
    return F.relu(source[mask] - candidate[mask] - float(allowed_drop)).mean()


def source_function_anchor(
    candidate_margin: Tensor,
    source_margin: Tensor,
    target: Tensor,
    *,
    threshold: float,
    positive_weight: float = 1.0,
    boundary_temperature: float = 1.0,
    boundary_emphasis: float = 1.0,
    beta: float = 0.5,
) -> Tensor:
    """Preserve the source decision geometry while allowing robust adaptation.

    The old one-sided guard protects only already-correct training decisions.
    This function also anchors the *relative distance* to the deployed
    threshold.  Patients near that boundary receive more weight because small
    strict-function drift there is most likely to trade away a correct result.
    """

    if positive_weight <= 0.0:
        raise ValueError("positive_weight must be positive")
    if boundary_temperature <= 0.0:
        raise ValueError("boundary_temperature must be positive")
    if boundary_emphasis < 0.0:
        raise ValueError("boundary_emphasis must be nonnegative")
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    candidate = candidate_margin.reshape(-1) - float(threshold)
    source = source_margin.detach().reshape(-1) - float(threshold)
    if candidate.shape != source.shape:
        raise ValueError("candidate and source margins must have the same shape")
    class_weight = binary_class_weights(
        target, positive_weight=positive_weight
    ).to(candidate.device, candidate.dtype)
    boundary_weight = 1.0 + float(boundary_emphasis) * torch.exp(
        -source.abs() / float(boundary_temperature)
    )
    per_sample = F.smooth_l1_loss(
        candidate,
        source,
        reduction="none",
        beta=float(beta),
    )
    return _normalized_weighted_mean(
        per_sample,
        class_weight * boundary_weight,
    )


def teacher_margin_alignment(
    student_margin: Tensor,
    teacher_margin: Tensor,
    target: Tensor,
    *,
    positive_weight: float = 1.0,
    beta: float = 1.0,
) -> Tensor:
    """Class-aware smooth alignment to a frozen long-context teacher."""

    if beta <= 0.0:
        raise ValueError("beta must be positive")
    student = student_margin.reshape(-1)
    teacher = teacher_margin.detach().reshape(-1)
    if student.shape != teacher.shape:
        raise ValueError("student and teacher margins must have the same shape")
    per_sample = F.smooth_l1_loss(
        student,
        teacher,
        reduction="none",
        beta=float(beta),
    )
    weight = binary_class_weights(
        target, positive_weight=positive_weight
    ).to(student.device, student.dtype)
    return _normalized_weighted_mean(per_sample, weight)


def linear_ramp(
    epoch: int,
    epochs: int,
    *,
    start: float,
    end: float,
) -> float:
    """Deterministic epoch curriculum used by the reproducible Stage-D run."""

    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if epoch <= 1 or epochs == 1:
        return float(start)
    fraction = min(max((int(epoch) - 1) / (int(epochs) - 1), 0.0), 1.0)
    return float(start) + fraction * (float(end) - float(start))
