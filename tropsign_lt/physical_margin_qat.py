"""Lower-tail Physical-Margin objectives for exact-Gazelle QAT.

The utilities in this module deliberately separate training-time stochastic
trajectories from deployment.  A model may be optimized with repeated exact
Gazelle-twin observations while the exported graph remains one ordinary
PyramidTail forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


CONV3_TRAINABLE_NAMES = frozenset(
    {
        "conv3.weight",
        "conv3.bias",
        "bn3.weight",
        "bn3.bias",
    }
)


def true_class_pair_margins(logits: Tensor, labels: Tensor) -> Tensor:
    """Return true-class margins against every rival.

    ``logits`` may be ``[B,C]`` or repeated trajectories ``[R,B,C]``.  The
    true-class entry is set to positive infinity so reductions over the class
    dimension naturally ignore it.
    """

    if logits.ndim == 2:
        values = logits.unsqueeze(0)
        squeeze = True
    elif logits.ndim == 3:
        values = logits
        squeeze = False
    else:
        raise ValueError("logits must have shape [B,C] or [R,B,C]")
    if labels.ndim != 1 or labels.shape[0] != values.shape[1]:
        raise ValueError("labels must match the sample dimension")
    if values.shape[2] < 2:
        raise ValueError("at least two classes are required")
    if torch.any(labels < 0) or torch.any(labels >= values.shape[2]):
        raise ValueError("labels lie outside the class range")
    indices = labels.reshape(1, -1, 1).expand(values.shape[0], -1, -1)
    true = values.gather(2, indices)
    margins = true - values
    margins = margins.scatter(2, indices, float("inf"))
    return margins.squeeze(0) if squeeze else margins


def true_class_margin(logits: Tensor, labels: Tensor) -> Tensor:
    """Return the true logit minus the strongest rival for each sample."""

    return true_class_pair_margins(logits, labels).amin(dim=-1)


def fraction_tail_mean(
    values: Tensor,
    fraction: float,
    *,
    largest: bool,
) -> Tensor:
    """Mean of the largest or smallest frozen fraction of a vector."""

    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("values must be a non-empty vector")
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must lie in (0,1]")
    count = max(1, int(math.ceil(float(fraction) * values.numel())))
    return torch.topk(values, count, largest=largest, sorted=False).values.mean()


@dataclass(frozen=True)
class PhysicalTailLoss:
    total: Tensor
    mean_penalty: Tensor
    cvar_penalty: Tensor
    robust_margin: Tensor
    mean_margin: Tensor
    margin_std: Tensor

    def detached_metrics(self) -> dict[str, float]:
        robust = self.robust_margin.detach().to(torch.float32)
        return {
            "total": float(self.total.detach().item()),
            "mean_penalty": float(self.mean_penalty.detach().item()),
            "cvar_penalty": float(self.cvar_penalty.detach().item()),
            "robust_margin_mean": float(robust.mean().item()),
            "robust_margin_q05": float(torch.quantile(robust, 0.05).item()),
        }


def physical_margin_tail_loss(
    repeated_logits: Tensor,
    labels: Tensor,
    *,
    kappa: float,
    target_margin: float,
    cvar_fraction: float,
    mean_weight: float,
    cvar_weight: float,
    variance_epsilon: float = 1e-6,
) -> PhysicalTailLoss:
    """Penalize the lowest physical true-class margin, including variance.

    For each true-class/rival pair, the robust margin is

    ``mean(margin) - kappa * std(margin)``.

    The sample statistic is the smallest robust rival margin.  Softplus gives
    a smooth barrier and CVaR concentrates gradient on the worst samples.
    """

    if repeated_logits.ndim != 3 or repeated_logits.shape[0] < 2:
        raise ValueError("at least two trajectories [R,B,C] are required")
    for name, value in (
        ("kappa", kappa),
        ("target_margin", target_margin),
        ("mean_weight", mean_weight),
        ("cvar_weight", cvar_weight),
    ):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if kappa < 0.0 or mean_weight < 0.0 or cvar_weight < 0.0:
        raise ValueError("kappa and loss weights must be non-negative")
    if mean_weight + cvar_weight <= 0.0:
        raise ValueError("at least one tail-loss weight must be positive")
    if variance_epsilon <= 0.0:
        raise ValueError("variance_epsilon must be positive")

    pair = true_class_pair_margins(repeated_logits, labels)
    pair_mean = pair.mean(dim=0)
    # The true-class entries are +inf and must be masked before variance.
    true_mask = F.one_hot(labels, num_classes=repeated_logits.shape[-1]).bool()
    finite_pair = pair.masked_fill(true_mask.unsqueeze(0), 0.0)
    pair_mean = pair_mean.masked_fill(true_mask, float("inf"))
    pair_std = finite_pair.std(dim=0, unbiased=False)
    pair_std = torch.sqrt(pair_std.square() + float(variance_epsilon))
    pair_std = pair_std.masked_fill(true_mask, 0.0)
    robust_pair = pair_mean - float(kappa) * pair_std
    robust_margin = robust_pair.amin(dim=1)
    mean_margin = pair_mean.amin(dim=1)
    closest = robust_pair.argmin(dim=1, keepdim=True)
    margin_std = pair_std.gather(1, closest).squeeze(1)
    penalties = F.softplus(float(target_margin) - robust_margin)
    mean_penalty = penalties.mean()
    cvar_penalty = fraction_tail_mean(
        penalties, cvar_fraction, largest=True
    )
    total = (
        float(mean_weight) * mean_penalty
        + float(cvar_weight) * cvar_penalty
    )
    return PhysicalTailLoss(
        total=total,
        mean_penalty=mean_penalty,
        cvar_penalty=cvar_penalty,
        robust_margin=robust_margin,
        mean_margin=mean_margin,
        margin_std=margin_std,
    )


@dataclass(frozen=True)
class MarginBarrierLoss:
    total: Tensor
    mean_penalty: Tensor
    cvar_penalty: Tensor
    protected_count: int
    candidate_margin: Tensor
    source_margin: Tensor


def source_correct_margin_barrier(
    candidate_logits: Tensor,
    source_logits: Tensor,
    labels: Tensor,
    *,
    tolerance: float,
    cvar_fraction: float,
    mean_weight: float = 0.5,
    cvar_weight: float = 0.5,
) -> MarginBarrierLoss:
    """Protect margins of samples that the frozen source predicts correctly."""

    if candidate_logits.shape != source_logits.shape:
        raise ValueError("candidate and source logits must share shape")
    if candidate_logits.ndim != 2:
        raise ValueError("candidate and source logits must be [B,C]")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    if mean_weight < 0.0 or cvar_weight < 0.0:
        raise ValueError("barrier weights must be non-negative")
    if mean_weight + cvar_weight <= 0.0:
        raise ValueError("at least one barrier weight must be positive")

    candidate_margin = true_class_margin(candidate_logits, labels)
    source_margin = true_class_margin(source_logits, labels)
    protected = source_logits.detach().argmax(dim=1) == labels
    if bool(protected.any()):
        penalties = F.relu(
            source_margin.detach()[protected]
            - float(tolerance)
            - candidate_margin[protected]
        )
        mean_penalty = penalties.mean()
        cvar_penalty = fraction_tail_mean(
            penalties, cvar_fraction, largest=True
        )
    else:
        zero = candidate_logits.sum() * 0.0
        mean_penalty = zero
        cvar_penalty = zero
    return MarginBarrierLoss(
        total=(
            float(mean_weight) * mean_penalty
            + float(cvar_weight) * cvar_penalty
        ),
        mean_penalty=mean_penalty,
        cvar_penalty=cvar_penalty,
        protected_count=int(protected.sum().item()),
        candidate_margin=candidate_margin,
        source_margin=source_margin.detach(),
    )


def freeze_except_conv3(model: nn.Module) -> list[str]:
    """Freeze a PyramidTail model except Conv3 and its BN affine pair."""

    names: list[str] = []
    known = {name for name, _ in model.named_parameters()}
    missing = sorted(CONV3_TRAINABLE_NAMES.difference(known))
    if missing:
        raise ValueError(f"model lacks required Conv3 parameters: {missing}")
    for name, parameter in model.named_parameters():
        trainable = name in CONV3_TRAINABLE_NAMES
        parameter.requires_grad_(trainable)
        if trainable:
            names.append(name)
    return names


def changed_state_names(
    source: Mapping[str, Tensor],
    candidate: Mapping[str, Tensor],
) -> list[str]:
    """List exact state tensors that differ between two checkpoints."""

    if source.keys() != candidate.keys():
        raise ValueError("state dictionaries have different keys")
    changed = [
        name
        for name in source
        if not torch.equal(source[name].detach().cpu(), candidate[name].detach().cpu())
    ]
    return sorted(changed)


def lower_tail_mean(values: Sequence[float] | np.ndarray, fraction: float) -> float:
    """NumPy lower-tail mean used by frozen guard selection."""

    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("values must be finite and non-empty")
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must lie in (0,1]")
    count = max(1, int(math.ceil(float(fraction) * array.size)))
    return float(np.mean(np.partition(array, count - 1)[:count]))


def select_guard_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_row: Mapping[str, Any],
    minimum_tail_rho_gain: float,
) -> dict[str, Any]:
    """Select a strict-safe lower-tail checkpoint or fall back to source."""

    if minimum_tail_rho_gain < 0.0:
        raise ValueError("minimum_tail_rho_gain must be non-negative")
    if not rows:
        raise ValueError("candidate rows are empty")
    source_strict = int(source_row["strict_correct"])
    source_off = int(source_row["twin_off_correct"])
    source_tail = float(source_row["tail_rho_mean"])
    feasible = [
        row
        for row in rows
        if int(row["strict_correct"]) >= source_strict
        and int(row["twin_off_correct"]) >= source_off
        and int(row["strict_regressions"]) <= int(row["strict_recoveries"])
    ]
    if not feasible:
        return {
            **dict(source_row),
            "fallback_to_source": True,
            "feasible_count": 0,
            "tail_rho_gain": 0.0,
        }
    best = max(
        feasible,
        key=lambda row: (
            float(row["tail_rho_mean"]),
            -float(row["mean_cantelli_risk"]),
            float(row["noisy_mean_correct"]),
            int(row["strict_correct"]),
            -int(row["epoch"]),
        ),
    )
    gain = float(best["tail_rho_mean"]) - source_tail
    if gain < float(minimum_tail_rho_gain):
        return {
            **dict(source_row),
            "fallback_to_source": True,
            "feasible_count": len(feasible),
            "tail_rho_gain": 0.0,
        }
    return {
        **dict(best),
        "fallback_to_source": False,
        "feasible_count": len(feasible),
        "tail_rho_gain": gain,
    }
