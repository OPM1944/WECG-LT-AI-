"""Scalar native-margin calibration for binary ECG classifiers.

The deployed RhythmTail model already uses one scalar probability threshold.
This module calibrates that existing decision boundary against one-shot native
LTsim margins.  It does not add parameters, matrix operations, or MVM calls.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor


Objective = Literal["accuracy", "balanced_accuracy"]


@dataclass(frozen=True)
class MarginThresholdResult:
    threshold: float
    objective: str
    accuracy: float
    balanced_accuracy: float
    sensitivity: float
    specificity: float
    correct: int
    samples: int


def probability_to_margin(probability: float) -> float:
    """Convert a sigmoid probability threshold to a one-logit margin."""

    if not 0.0 < probability < 1.0:
        raise ValueError("probability threshold must lie strictly between zero and one")
    return math.log(float(probability) / (1.0 - float(probability)))


def margin_to_probability(margin: float) -> float:
    """Numerically stable scalar sigmoid."""

    value = float(margin)
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _validate(target: Tensor, margin: Tensor) -> tuple[Tensor, Tensor]:
    target = torch.as_tensor(target, dtype=torch.long).reshape(-1).cpu()
    margin = torch.as_tensor(margin, dtype=torch.float64).reshape(-1).cpu()
    if target.numel() != margin.numel() or target.numel() < 2:
        raise ValueError("target and margin must contain the same two or more samples")
    if not torch.all((target == 0) | (target == 1)):
        raise ValueError("target must be binary")
    if not torch.isfinite(margin).all():
        raise ValueError("margin contains non-finite values")
    return target, margin


def evaluate_margin_threshold(
    target: Tensor,
    margin: Tensor,
    threshold: float,
    *,
    objective: Objective = "accuracy",
) -> MarginThresholdResult:
    target, margin = _validate(target, margin)
    prediction = (margin >= float(threshold)).to(torch.long)
    tp = int(((target == 1) & (prediction == 1)).sum().item())
    tn = int(((target == 0) & (prediction == 0)).sum().item())
    fp = int(((target == 0) & (prediction == 1)).sum().item())
    fn = int(((target == 1) & (prediction == 0)).sum().item())
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    balanced = 0.5 * (sensitivity + specificity)
    correct = tp + tn
    return MarginThresholdResult(
        threshold=float(threshold),
        objective=str(objective),
        accuracy=correct / target.numel(),
        balanced_accuracy=balanced,
        sensitivity=sensitivity,
        specificity=specificity,
        correct=correct,
        samples=int(target.numel()),
    )


def fit_margin_threshold(
    target: Tensor,
    margin: Tensor,
    *,
    objective: Objective = "accuracy",
    anchor_threshold: float = 0.0,
) -> MarginThresholdResult:
    """Fit an exact empirical threshold with deterministic conservative ties."""

    if objective not in ("accuracy", "balanced_accuracy"):
        raise ValueError(f"unsupported threshold objective: {objective}")
    target, margin = _validate(target, margin)
    unique = torch.unique(margin).sort().values
    span = max(float(unique[-1] - unique[0]), 1.0)
    epsilon = max(span * 1e-9, 1e-9)
    if unique.numel() == 1:
        candidates = torch.tensor(
            [float(unique[0] - epsilon), float(unique[0] + epsilon)],
            dtype=torch.float64,
        )
    else:
        candidates = torch.cat(
            (
                unique[:1] - epsilon,
                0.5 * (unique[:-1] + unique[1:]),
                unique[-1:] + epsilon,
            )
        )

    best: MarginThresholdResult | None = None
    best_key: tuple[float, float, float, float] | None = None
    for value in candidates.tolist():
        result = evaluate_margin_threshold(
            target,
            margin,
            float(value),
            objective=objective,
        )
        primary = (
            result.accuracy if objective == "accuracy" else result.balanced_accuracy
        )
        secondary = (
            result.balanced_accuracy if objective == "accuracy" else result.accuracy
        )
        key = (
            primary,
            secondary,
            min(result.sensitivity, result.specificity),
            -abs(float(value) - float(anchor_threshold)),
        )
        if best_key is None or key > best_key:
            best = result
            best_key = key
    assert best is not None
    return best


def stratified_cross_validated_threshold(
    target: Tensor,
    margin: Tensor,
    *,
    folds: int = 5,
    objective: Objective = "accuracy",
    anchor_threshold: float = 0.0,
) -> dict[str, object]:
    """Estimate threshold transfer using deterministic stratified folds."""

    target, margin = _validate(target, margin)
    if folds < 2:
        raise ValueError("cross-validation requires at least two folds")
    assignment = torch.empty(target.numel(), dtype=torch.long)
    for label in (0, 1):
        indices = torch.nonzero(target == label, as_tuple=False).reshape(-1)
        assignment[indices] = torch.arange(indices.numel()) % folds

    predictions = torch.empty_like(target)
    rows: list[dict[str, object]] = []
    for fold in range(folds):
        holdout = assignment == fold
        fitted = fit_margin_threshold(
            target[~holdout],
            margin[~holdout],
            objective=objective,
            anchor_threshold=anchor_threshold,
        )
        predictions[holdout] = (margin[holdout] >= fitted.threshold).to(torch.long)
        held = evaluate_margin_threshold(
            target[holdout],
            margin[holdout],
            fitted.threshold,
            objective=objective,
        )
        rows.append(
            {
                "fold": fold,
                "fit_threshold": fitted.threshold,
                "fit_probability_threshold": margin_to_probability(fitted.threshold),
                "holdout_correct": held.correct,
                "holdout_samples": held.samples,
                "holdout_accuracy": held.accuracy,
                "holdout_balanced_accuracy": held.balanced_accuracy,
            }
        )

    aggregate = evaluate_margin_threshold(
        target,
        torch.where(predictions == 1, torch.ones_like(margin), -torch.ones_like(margin)),
        0.0,
        objective=objective,
    )
    return {
        "folds": folds,
        "correct": aggregate.correct,
        "samples": aggregate.samples,
        "accuracy": aggregate.accuracy,
        "balanced_accuracy": aggregate.balanced_accuracy,
        "rows": rows,
    }
