"""Reference competition scoring formula from the local two-page rule PDF."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ScoreBreakdown:
    gate: int
    optical_ratio_score: float
    accuracy_score: float
    latency_score: float
    total: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def competition_score(
    optical_ratio: float,
    accuracy: float,
    latency_s: float,
) -> ScoreBreakdown:
    """Apply ``S = G * (S_ratio + S_acc + S_lat)`` exactly."""

    optical_ratio = float(optical_ratio)
    accuracy = float(accuracy)
    latency_s = float(latency_s)
    if not 0.0 <= optical_ratio <= 1.0:
        raise ValueError("optical_ratio must be in [0,1]")
    if not 0.0 <= accuracy <= 1.0:
        raise ValueError("accuracy must be in [0,1]")
    if not math.isfinite(latency_s) or latency_s < 0.0:
        raise ValueError("latency_s must be finite and nonnegative")

    gate = int(optical_ratio > 0.5 and accuracy > 0.85)
    if not gate:
        return ScoreBreakdown(0, 0.0, 0.0, 0.0, 0.0)

    ratio_score = 20.0 * (optical_ratio - 0.5) / 0.5
    accuracy_score = 5.0 * ((accuracy - 0.85) / 0.15) ** 2
    if latency_s > 3.6:
        latency_score = 0.0
    elif latency_s > 0.36:
        latency_score = 3.0 * (3.6 - latency_s) / 3.24
    else:
        latency_score = 3.0 + 2.0 * (0.36 - latency_s) / 0.36
    total = ratio_score + accuracy_score + latency_score
    return ScoreBreakdown(1, ratio_score, accuracy_score, latency_score, total)


def break_even_accuracy(
    *,
    target_total: float,
    optical_ratio: float,
    latency_s: float,
) -> float:
    """Minimum accuracy needed to equal a target score at fixed ratio/latency."""

    probe = competition_score(optical_ratio, 1.0, latency_s)
    non_accuracy = probe.optical_ratio_score + probe.latency_score
    needed_accuracy_score = max(float(target_total) - non_accuracy, 0.0)
    accuracy = 0.85 + 0.15 * math.sqrt(needed_accuracy_score / 5.0)
    return float(accuracy)
