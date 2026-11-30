"""Statistical certificates for paired LTsim physical-margin experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


def _as_logits_repeats(logits: np.ndarray) -> np.ndarray:
    value = np.asarray(logits, dtype=np.float64)
    if value.ndim != 3:
        raise ValueError("logits must have shape [repeats, samples, classes]")
    if value.shape[0] < 2:
        raise ValueError("at least two stochastic repeats are required")
    if value.shape[1] <= 0 or value.shape[2] < 2:
        raise ValueError("logits must contain samples and at least two classes")
    if not np.isfinite(value).all():
        raise ValueError("logits contain non-finite values")
    return value


def _as_labels(labels: np.ndarray, *, samples: int, classes: int) -> np.ndarray:
    value = np.asarray(labels, dtype=np.int64).reshape(-1)
    if value.shape != (samples,):
        raise ValueError("labels do not match the sample dimension")
    if np.any(value < 0) or np.any(value >= classes):
        raise ValueError("labels lie outside the class range")
    return value


@dataclass(frozen=True)
class CantelliRisk:
    sample_risk: np.ndarray
    minimum_normalized_margin: np.ndarray
    pair_mean: np.ndarray
    pair_variance: np.ndarray

    def summary(self) -> dict[str, Any]:
        risk = self.sample_risk
        rho = self.minimum_normalized_margin
        return {
            "samples": int(risk.size),
            "mean_risk_bound": float(np.mean(risk)),
            "risk_q50": float(np.quantile(risk, 0.50)),
            "risk_q90": float(np.quantile(risk, 0.90)),
            "risk_saturated_fraction": float(np.mean(risk >= 1.0 - 1e-12)),
            "minimum_rho_mean": float(np.mean(rho)),
            "minimum_rho_q05": float(np.quantile(rho, 0.05)),
            "minimum_rho_q50": float(np.quantile(rho, 0.50)),
        }


def cantelli_risk_from_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    variance_epsilon: float = 1e-12,
) -> CantelliRisk:
    """Return a distribution-free union-bound certificate from final logits.

    The stochastic unit is a complete network trajectory. Static transfer,
    nonlinear gate changes and correlated class residuals are already folded
    into the observed final-logit margins.
    """

    if variance_epsilon <= 0.0:
        raise ValueError("variance_epsilon must be positive")
    values = _as_logits_repeats(logits)
    _, samples, classes = values.shape
    target = _as_labels(labels, samples=samples, classes=classes)
    true_logits = np.take_along_axis(
        values, target[None, :, None], axis=2
    )
    margins = true_logits - values
    pair_mean = np.mean(margins, axis=0)
    pair_variance = np.var(margins, axis=0, ddof=1)
    true_mask = np.zeros((samples, classes), dtype=bool)
    true_mask[np.arange(samples), target] = True

    positive = pair_mean > 0.0
    terms = np.ones_like(pair_mean, dtype=np.float64)
    safe = positive & ~true_mask
    terms[safe] = pair_variance[safe] / (
        pair_variance[safe] + np.square(pair_mean[safe])
    )
    terms[true_mask] = 0.0
    sample_risk = np.minimum(1.0, np.sum(terms, axis=1))

    normalized = pair_mean / np.sqrt(pair_variance + variance_epsilon)
    normalized[true_mask] = np.inf
    minimum_normalized = np.min(normalized, axis=1)
    return CantelliRisk(
        sample_risk=sample_risk,
        minimum_normalized_margin=minimum_normalized,
        pair_mean=pair_mean,
        pair_variance=pair_variance,
    )


def paired_correctness_counts(
    source_logits: np.ndarray,
    candidate_logits: np.ndarray,
    labels: np.ndarray,
) -> dict[str, int]:
    source = np.asarray(source_logits)
    candidate = np.asarray(candidate_logits)
    if source.ndim != 2 or candidate.shape != source.shape:
        raise ValueError("paired logits must share shape [samples, classes]")
    target = _as_labels(
        labels, samples=source.shape[0], classes=source.shape[1]
    )
    source_prediction = np.argmax(source, axis=1)
    candidate_prediction = np.argmax(candidate, axis=1)
    source_correct = source_prediction == target
    candidate_correct = candidate_prediction == target
    return {
        "samples": int(target.size),
        "source_correct": int(np.sum(source_correct)),
        "candidate_correct": int(np.sum(candidate_correct)),
        "recoveries": int(np.sum(~source_correct & candidate_correct)),
        "regressions": int(np.sum(source_correct & ~candidate_correct)),
        "prediction_changes": int(np.sum(source_prediction != candidate_prediction)),
    }


def _binomial_log_pmf(successes: int, trials: int) -> float:
    return (
        math.lgamma(trials + 1)
        - math.lgamma(successes + 1)
        - math.lgamma(trials - successes + 1)
        - trials * math.log(2.0)
    )


def _binomial_lower_tail(successes: int, trials: int) -> float:
    if successes < 0:
        return 0.0
    if successes >= trials:
        return 1.0
    if successes > trials // 2:
        return max(
            0.0,
            1.0
            - math.fsum(
                math.exp(_binomial_log_pmf(value, trials))
                for value in range(successes + 1, trials + 1)
            ),
        )
    return min(
        1.0,
        math.fsum(
            math.exp(_binomial_log_pmf(value, trials))
            for value in range(successes + 1)
        ),
    )


def exact_mcnemar(recoveries: int, regressions: int) -> dict[str, float | int]:
    """Exact conditional McNemar test for candidate accuracy improvement."""

    b = int(recoveries)
    c = int(regressions)
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    discordant = b + c
    if discordant == 0:
        one_sided = 1.0
        two_sided = 1.0
    else:
        one_sided = 1.0 - _binomial_lower_tail(b - 1, discordant)
        lower = _binomial_lower_tail(min(b, c), discordant)
        upper = 1.0 - _binomial_lower_tail(max(b, c) - 1, discordant)
        two_sided = min(1.0, 2.0 * min(lower, upper))
    return {
        "recoveries": b,
        "regressions": c,
        "discordant": discordant,
        "one_sided_candidate_better_p": float(one_sided),
        "two_sided_p": float(two_sided),
    }


def paired_bootstrap_mean_delta(
    source_values: np.ndarray,
    candidate_values: np.ndarray,
    *,
    repetitions: int,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Paired sample bootstrap for candidate-minus-source scalar values."""

    source = np.asarray(source_values, dtype=np.float64).reshape(-1)
    candidate = np.asarray(candidate_values, dtype=np.float64).reshape(-1)
    if source.shape != candidate.shape or source.size == 0:
        raise ValueError("paired values must be non-empty and share shape")
    if repetitions <= 0:
        raise ValueError("bootstrap repetitions must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0,1)")
    delta = candidate - source
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(repetitions), dtype=np.float64)
    for index in range(int(repetitions)):
        positions = rng.integers(0, delta.size, size=delta.size)
        draws[index] = float(np.mean(delta[positions]))
    alpha = 1.0 - float(confidence)
    return {
        "samples": int(delta.size),
        "repetitions": int(repetitions),
        "seed": int(seed),
        "point_delta": float(np.mean(delta)),
        "confidence": float(confidence),
        "lower": float(np.quantile(draws, alpha / 2.0)),
        "upper": float(np.quantile(draws, 1.0 - alpha / 2.0)),
        "probability_delta_below_zero": float(np.mean(draws < 0.0)),
    }


def hierarchical_cantelli_delta(
    source_logits: np.ndarray,
    candidate_logits: np.ndarray,
    labels: np.ndarray,
    *,
    repetitions: int,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Bootstrap samples and shared noise trajectories for Cantelli delta."""

    source = _as_logits_repeats(source_logits)
    candidate = _as_logits_repeats(candidate_logits)
    if source.shape != candidate.shape:
        raise ValueError("source and candidate repeat logits differ in shape")
    repeats, samples, classes = source.shape
    target = _as_labels(labels, samples=samples, classes=classes)
    if repetitions <= 0:
        raise ValueError("bootstrap repetitions must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0,1)")

    source_point = cantelli_risk_from_logits(source, target)
    candidate_point = cantelli_risk_from_logits(candidate, target)
    point_delta = float(
        np.mean(candidate_point.sample_risk - source_point.sample_risk)
    )
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(repetitions), dtype=np.float64)
    for index in range(int(repetitions)):
        repeat_positions = rng.integers(0, repeats, size=repeats)
        sample_positions = rng.integers(0, samples, size=samples)
        source_risk = cantelli_risk_from_logits(
            source[repeat_positions], target
        ).sample_risk
        candidate_risk = cantelli_risk_from_logits(
            candidate[repeat_positions], target
        ).sample_risk
        draws[index] = float(
            np.mean(
                candidate_risk[sample_positions]
                - source_risk[sample_positions]
            )
        )
    alpha = 1.0 - float(confidence)
    return {
        "samples": int(samples),
        "noise_repeats": int(repeats),
        "bootstrap_repetitions": int(repetitions),
        "seed": int(seed),
        "point_delta": point_delta,
        "confidence": float(confidence),
        "lower": float(np.quantile(draws, alpha / 2.0)),
        "upper": float(np.quantile(draws, 1.0 - alpha / 2.0)),
        "probability_delta_below_zero": float(np.mean(draws < 0.0)),
    }


def hierarchical_accuracy_interaction(
    source_on_correct: np.ndarray,
    candidate_on_correct: np.ndarray,
    source_off_correct: np.ndarray,
    candidate_off_correct: np.ndarray,
    *,
    repetitions: int,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Bootstrap the noise-on versus noise-off candidate interaction."""

    source_on = np.asarray(source_on_correct, dtype=np.float64)
    candidate_on = np.asarray(candidate_on_correct, dtype=np.float64)
    if source_on.ndim != 2 or candidate_on.shape != source_on.shape:
        raise ValueError("noise-on correctness must share [repeats,samples]")
    source_off = np.asarray(source_off_correct, dtype=np.float64).reshape(-1)
    candidate_off = np.asarray(candidate_off_correct, dtype=np.float64).reshape(-1)
    if (
        source_off.shape != candidate_off.shape
        or source_off.size != source_on.shape[1]
    ):
        raise ValueError("noise-off correctness differs from noise-on samples")
    if repetitions <= 0:
        raise ValueError("bootstrap repetitions must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0,1)")

    on_delta = candidate_on - source_on
    off_delta = candidate_off - source_off
    point = float(np.mean(on_delta) - np.mean(off_delta))
    repeats, samples = source_on.shape
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(repetitions), dtype=np.float64)
    for index in range(int(repetitions)):
        repeat_positions = rng.integers(0, repeats, size=repeats)
        sample_positions = rng.integers(0, samples, size=samples)
        draws[index] = float(
            np.mean(on_delta[repeat_positions][:, sample_positions])
            - np.mean(off_delta[sample_positions])
        )
    alpha = 1.0 - float(confidence)
    return {
        "samples": int(samples),
        "noise_repeats": int(repeats),
        "bootstrap_repetitions": int(repetitions),
        "seed": int(seed),
        "point_interaction": point,
        "confidence": float(confidence),
        "lower": float(np.quantile(draws, alpha / 2.0)),
        "upper": float(np.quantile(draws, 1.0 - alpha / 2.0)),
        "probability_interaction_above_zero": float(np.mean(draws > 0.0)),
    }
