"""Decision helper for the early-stride strict-uint4 gate."""

from __future__ import annotations


def strict_spatial_gate(
    validation_accuracy: float, *, minimum_accuracy: float = 0.98
) -> dict[str, bool]:
    passed = float(validation_accuracy) >= float(minimum_accuracy)
    return {
        "strict_uint4_validation_accuracy": passed,
        "native_escalation": passed,
    }
