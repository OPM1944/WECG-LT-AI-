"""Second speed-priority spatial schedule for the compact TT100K student."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .tiny_distill_net import TinyDistillNetSpec, compute_tiny_distill_resources


SOURCE_STRIDES = (2, 2, 2, 1, 2, 1)
DOUBLE_EARLY_STRIDES = (2, 2, 2, 2, 1, 1)


def convolution_spatial_sizes(spec: TinyDistillNetSpec) -> tuple[int, ...]:
    size = int(spec.image_size)
    sizes = []
    if not (len(spec.kernels) == len(spec.strides) == len(spec.paddings)):
        raise ValueError("convolution schedule fields have different lengths")
    for index in range(len(spec.kernels)):
        kernel = int(spec.kernels[index])
        stride = int(spec.strides[index])
        padding = int(spec.paddings[index])
        size = (size + 2 * padding - kernel) // stride + 1
        if size <= 0:
            raise ValueError("convolution schedule collapses the spatial grid")
        sizes.append(size)
    return tuple(sizes)


def double_early_stride_spec(source: TinyDistillNetSpec) -> TinyDistillNetSpec:
    """Move the conv5 downsampling boundary to conv4."""

    if tuple(source.strides) != SOURCE_STRIDES:
        raise ValueError("double-early candidate requires the selected early-stride source")
    return replace(source, strides=DOUBLE_EARLY_STRIDES)


def comparison(
    reference: TinyDistillNetSpec,
    source: TinyDistillNetSpec,
    candidate: TinyDistillNetSpec,
) -> dict[str, Any]:
    reference_resources = compute_tiny_distill_resources(reference)
    source_resources = compute_tiny_distill_resources(source)
    candidate_resources = compute_tiny_distill_resources(candidate)
    return {
        "reference_spatial_sizes": list(convolution_spatial_sizes(reference)),
        "source_spatial_sizes": list(convolution_spatial_sizes(source)),
        "candidate_spatial_sizes": list(convolution_spatial_sizes(candidate)),
        "reference_macs": int(reference_resources.trainable_optical_macs),
        "source_macs": int(source_resources.trainable_optical_macs),
        "candidate_macs": int(candidate_resources.trainable_optical_macs),
        "mac_reduction_vs_reference_fraction": float(
            1.0
            - candidate_resources.trainable_optical_macs
            / reference_resources.trainable_optical_macs
        ),
        "mac_reduction_vs_source_fraction": float(
            1.0
            - candidate_resources.trainable_optical_macs
            / source_resources.trainable_optical_macs
        ),
        "parameter_delta_vs_source": int(
            candidate_resources.trainable_parameters - source_resources.trainable_parameters
        ),
    }


def float_gates(
    *,
    validation_accuracy: float,
    source_validation_accuracy: float,
    mac_reduction_vs_reference_fraction: float,
    minimum_accuracy: float = 0.975,
    maximum_drop_vs_source: float = 0.0075,
    minimum_mac_reduction_vs_reference: float = 0.40,
) -> dict[str, bool]:
    gates = {
        "validation_accuracy": float(validation_accuracy) >= float(minimum_accuracy),
        "accuracy_delta_vs_source": (
            float(validation_accuracy) - float(source_validation_accuracy)
        )
        >= -float(maximum_drop_vs_source),
        "mac_reduction_vs_reference": float(mac_reduction_vs_reference_fraction)
        >= float(minimum_mac_reduction_vs_reference),
    }
    gates["all"] = all(gates.values())
    return gates

