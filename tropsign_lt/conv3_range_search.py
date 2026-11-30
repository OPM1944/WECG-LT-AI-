"""Frozen scalar-range selection for the vulnerable PyramidTail Conv3 MVM."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence


RANGE_OBJECTIVES = ("strict", "static", "profile")


def scale_activation_range(
    activation_scales: Mapping[str, float],
    *,
    layer: str,
    multiplier: float,
) -> dict[str, float]:
    """Return a copy with exactly one positive activation scale changed."""

    if layer not in activation_scales:
        raise KeyError(f"missing activation scale: {layer}")
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("multiplier must be finite and positive")
    result = {str(name): float(value) for name, value in activation_scales.items()}
    if any(not math.isfinite(value) or value <= 0.0 for value in result.values()):
        raise ValueError("all activation scales must be finite and positive")
    result[layer] *= float(multiplier)
    return result


def objective_value(row: Mapping[str, Any], objective: str) -> float:
    if objective == "strict":
        return float(row["selection_strict_correct"])
    if objective == "static":
        return float(row["selection_twin_off_correct"])
    if objective == "profile":
        return float(row["selection_robust_correct"])
    raise ValueError(f"unsupported range objective: {objective}")


@dataclass(frozen=True)
class RangeSelection:
    objective: str
    multiplier: float
    value: float
    gain_over_source: float
    fallback_to_source: bool
    feasible_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "multiplier": self.multiplier,
            "value": self.value,
            "gain_over_source": self.gain_over_source,
            "fallback_to_source": self.fallback_to_source,
            "feasible_count": self.feasible_count,
        }


def select_range_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    objective: str,
    source_multiplier: float,
    minimum_gain: float,
) -> RangeSelection:
    """Select a train-only feasible range or deterministically fall back."""

    if objective not in RANGE_OBJECTIVES:
        raise ValueError(f"unsupported range objective: {objective}")
    if minimum_gain < 0.0:
        raise ValueError("minimum_gain must be non-negative")
    source_rows = [
        row
        for row in rows
        if math.isclose(
            float(row["multiplier"]),
            float(source_multiplier),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ]
    if len(source_rows) != 1:
        raise ValueError("source multiplier must occur exactly once")
    source = source_rows[0]
    if not bool(source["feasible"]):
        raise ValueError("source multiplier must be feasible")
    feasible = [row for row in rows if bool(row["feasible"])]
    if not feasible:
        raise ValueError("range grid contains no feasible row")

    def key(row: Mapping[str, Any]) -> tuple[float, int, float, float]:
        return (
            objective_value(row, objective),
            int(row["selection_strict_correct"]),
            float(row["selection_strict_macro_f1"]),
            -abs(math.log(float(row["multiplier"]) / float(source_multiplier))),
        )

    best = max(feasible, key=key)
    source_value = objective_value(source, objective)
    gain = objective_value(best, objective) - source_value
    fallback = gain < float(minimum_gain)
    selected = source if fallback else best
    return RangeSelection(
        objective=objective,
        multiplier=float(selected["multiplier"]),
        value=objective_value(selected, objective),
        gain_over_source=objective_value(selected, objective) - source_value,
        fallback_to_source=fallback,
        feasible_count=len(feasible),
    )
