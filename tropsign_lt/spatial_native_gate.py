"""Paired native gates for the TT100K early-stride speed arm."""

from __future__ import annotations


def alternating_model_order(position: int) -> tuple[str, str]:
    if position < 0:
        raise ValueError("position must be non-negative")
    return ("candidate", "baseline") if position % 2 == 0 else ("baseline", "candidate")


def fake_pair_gates(
    *,
    baseline_agreement: float,
    candidate_agreement: float,
    baseline_max_abs_delta: float,
    candidate_max_abs_delta: float,
    agreement_minimum: float = 1.0,
    max_abs_delta_maximum: float = 1e-4,
) -> dict[str, bool]:
    gates = {
        "baseline_prediction_agreement": baseline_agreement >= agreement_minimum,
        "candidate_prediction_agreement": candidate_agreement >= agreement_minimum,
        "baseline_max_abs_logit_delta": baseline_max_abs_delta <= max_abs_delta_maximum,
        "candidate_max_abs_logit_delta": candidate_max_abs_delta <= max_abs_delta_maximum,
    }
    gates["all"] = all(gates.values())
    return gates


def paired_speed_gates(
    *,
    candidate_accuracy: float,
    candidate_reference_accuracy: float,
    baseline_accuracy: float,
    candidate_prediction_agreement: float,
    baseline_mean_latency_s: float,
    candidate_mean_latency_s: float,
    candidate_accuracy_minimum: float = 0.94,
    candidate_agreement_minimum: float = 0.90,
    candidate_delta_vs_reference_minimum: float = -0.03,
    candidate_delta_vs_baseline_minimum: float = -0.03,
    latency_reduction_minimum: float = 0.15,
) -> dict[str, bool | float]:
    if baseline_mean_latency_s <= 0.0 or candidate_mean_latency_s <= 0.0:
        raise ValueError("paired latencies must be positive")
    latency_reduction = 1.0 - candidate_mean_latency_s / baseline_mean_latency_s
    gates: dict[str, bool | float] = {
        "candidate_accuracy": candidate_accuracy >= candidate_accuracy_minimum,
        "candidate_prediction_agreement": (
            candidate_prediction_agreement >= candidate_agreement_minimum
        ),
        "candidate_accuracy_delta_vs_reference": (
            candidate_accuracy - candidate_reference_accuracy
            >= candidate_delta_vs_reference_minimum
        ),
        "candidate_accuracy_delta_vs_baseline": (
            candidate_accuracy - baseline_accuracy >= candidate_delta_vs_baseline_minimum
        ),
        "paired_mean_latency_reduction": latency_reduction >= latency_reduction_minimum,
        "latency_reduction_fraction": float(latency_reduction),
    }
    gates["all"] = all(
        bool(value)
        for key, value in gates.items()
        if key != "latency_reduction_fraction"
    )
    return gates
