"""Frozen spatial-schedule candidate for the compact TT100K student."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .tiny_distill_net import TinyDistillNetSpec, compute_tiny_distill_resources


BASE_STRIDES = (2, 2, 1, 2, 2, 1)
EARLY_STRIDE_SCHEDULE = (2, 2, 2, 1, 2, 1)


def convolution_spatial_sizes(spec: TinyDistillNetSpec) -> tuple[int, ...]:
    """Return the square output size after each convolution."""

    size = int(spec.image_size)
    sizes: list[int] = []
    for kernel, stride, padding in zip(
        spec.kernels, spec.strides, spec.paddings, strict=True
    ):
        size = (size + 2 * padding - kernel) // stride + 1
        if size <= 0:
            raise ValueError("convolution schedule collapses the spatial grid")
        sizes.append(size)
    return tuple(sizes)


def early_stride_spec(base: TinyDistillNetSpec) -> TinyDistillNetSpec:
    """Move the fourth block's downsampling boundary to the third block."""

    if tuple(base.strides) != BASE_STRIDES:
        raise ValueError("early-stride candidate requires the canonical base schedule")
    return replace(base, strides=EARLY_STRIDE_SCHEDULE)


def schedule_comparison(
    base: TinyDistillNetSpec, candidate: TinyDistillNetSpec
) -> dict[str, Any]:
    base_resources = compute_tiny_distill_resources(base)
    candidate_resources = compute_tiny_distill_resources(candidate)
    reduction = 1.0 - (
        candidate_resources.trainable_optical_macs
        / base_resources.trainable_optical_macs
    )
    return {
        "base_spatial_sizes": list(convolution_spatial_sizes(base)),
        "candidate_spatial_sizes": list(convolution_spatial_sizes(candidate)),
        "base_macs": int(base_resources.trainable_optical_macs),
        "candidate_macs": int(candidate_resources.trainable_optical_macs),
        "mac_reduction_fraction": float(reduction),
        "parameter_delta": int(
            candidate_resources.trainable_parameters
            - base_resources.trainable_parameters
        ),
    }


def float_schedule_gates(
    *,
    validation_accuracy: float,
    baseline_validation_accuracy: float,
    mac_reduction_fraction: float,
    minimum_accuracy: float = 0.982,
    maximum_accuracy_drop: float = 0.005,
    minimum_mac_reduction: float = 0.25,
) -> dict[str, bool]:
    gates = {
        "validation_accuracy": float(validation_accuracy) >= float(minimum_accuracy),
        "accuracy_delta": (
            float(validation_accuracy) - float(baseline_validation_accuracy)
        )
        >= -float(maximum_accuracy_drop),
        "mac_reduction": float(mac_reduction_fraction)
        >= float(minimum_mac_reduction),
    }
    gates["all"] = all(gates.values())
    return gates
