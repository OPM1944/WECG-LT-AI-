"""Label-free objectives for strict activation-scale calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class ScaleObjective:
    agreement: float
    kl_divergence: float
    logit_mse: float

    def key(self, *, distance_from_base: float = 0.0) -> tuple[float, float, float, float]:
        return (
            float(self.agreement),
            -float(self.kl_divergence),
            -float(self.logit_mse),
            -float(distance_from_base),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "agreement": float(self.agreement),
            "kl_divergence": float(self.kl_divergence),
            "logit_mse": float(self.logit_mse),
        }


def relative_scale_distance(
    scales: Mapping[str, float], base_scales: Mapping[str, float]
) -> float:
    if set(scales) != set(base_scales):
        raise ValueError("scale maps must share exactly the same layer names")
    distance = 0.0
    for name, base in base_scales.items():
        base_value = float(base)
        value = float(scales[name])
        if base_value <= 0.0 or value <= 0.0:
            raise ValueError("activation scales must be positive")
        distance += abs(value / base_value - 1.0)
    return distance


def holdout_prefers_candidate(
    candidate: ScaleObjective,
    baseline: ScaleObjective,
    *,
    candidate_distance: float,
) -> bool:
    return candidate.key(distance_from_base=candidate_distance) > baseline.key(
        distance_from_base=0.0
    )
