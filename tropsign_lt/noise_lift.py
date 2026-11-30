from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PopulationPrimitiveSpec:
    """Frozen scalar primitive used to test one-bit population readout.

    The 64 physical columns are exact copies.  A deployment observation uses
    four columns once; repeated calls in the primitive audit estimate its
    conditional distribution and are not part of the default inference path.
    """

    k_dimension: int = 8
    output_channels: int = 64
    replicas: int = 4
    input_bits: int = 4
    center_code: int = 8
    minimum_code: int = 0
    maximum_code: int = 15

    def __post_init__(self) -> None:
        if self.k_dimension != 8:
            raise ValueError("the current Gazelle primitive requires K=8")
        if self.output_channels <= 0 or self.replicas <= 0:
            raise ValueError("output channel and replica counts must be positive")
        if self.output_channels % self.replicas:
            raise ValueError("output channels must divide evenly into replica groups")
        if self.input_bits not in (2, 4, 8):
            raise ValueError("input_bits must be 2, 4 or 8")
        if not self.minimum_code <= self.center_code <= self.maximum_code:
            raise ValueError("center code must lie inside the sweep")
        if self.minimum_code < 0 or self.maximum_code >= 2**self.input_bits:
            raise ValueError("sweep codes exceed the unsigned input codebook")

    @property
    def groups(self) -> int:
        return self.output_channels // self.replicas

    @property
    def levels(self) -> tuple[int, ...]:
        return tuple(range(self.minimum_code, self.maximum_code + 1))


def build_scalar_margin_problem(
    spec: PopulationPrimitiveSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return uint inputs, exact-copy weights and the ideal integer margins."""

    levels = np.asarray(spec.levels, dtype=np.int32)
    inputs = np.full(
        (1, levels.size, spec.k_dimension),
        spec.center_code,
        dtype=np.int32,
    )
    inputs[0, :, 0] = levels
    base_weight = np.asarray([1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int32)
    weights = np.repeat(base_weight[:, None], spec.output_channels, axis=1)[None, :, :]
    margins = levels.astype(np.float64) - float(spec.center_code)
    observed = inputs[0].astype(np.int64) @ base_weight.astype(np.int64)
    if not np.array_equal(observed, margins.astype(np.int64)):
        raise AssertionError("constructed scalar problem does not realize the requested margins")
    assert_exact_weight_columns(weights)
    return inputs, weights, margins


def assert_exact_weight_columns(weights: np.ndarray) -> None:
    value = np.asarray(weights)
    if value.ndim != 3 or value.shape[0] != 1:
        raise ValueError("weights must have shape [1,K,N]")
    reference = value[:, :, :1]
    if not np.array_equal(value, np.repeat(reference, value.shape[2], axis=2)):
        raise ValueError("population primitive requires bit-exact copied weight columns")


def normalize_raw_observations(
    observations: np.ndarray,
    *,
    levels: int,
    channels: int,
) -> np.ndarray:
    value = np.asarray(observations)
    if value.ndim == 2:
        value = value[None, :, :]
    if value.ndim == 4 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim != 3 or value.shape[1:] != (levels, channels):
        raise ValueError(
            f"raw observations must have shape [shots,{levels},{channels}], got {value.shape}"
        )
    return value.astype(np.float64, copy=False)


def midpoint_channel_thresholds(
    clean_observations: np.ndarray,
    margins: np.ndarray,
) -> np.ndarray:
    clean = np.asarray(clean_observations, dtype=np.float64)
    if clean.ndim == 3:
        clean = clean.mean(axis=0)
    if clean.ndim != 2:
        raise ValueError("clean observations must have shape [levels,channels]")
    margins = np.asarray(margins, dtype=np.float64)
    below = np.flatnonzero(margins < 0)
    above = np.flatnonzero(margins >= 0)
    if not below.size or not above.size:
        raise ValueError("margin sweep must straddle zero")
    lower_index = int(below[-1])
    upper_index = int(above[0])
    return (clean[lower_index] + clean[upper_index]) / 2.0


def strict_common_transition_thresholds(
    clean_observations: np.ndarray,
    margins: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate one common latent transition despite integer-code plateaus.

    The original midpoint-at-zero rule can place some channels exactly on an
    integer output plateau.  With a strict ``raw > threshold`` comparator that
    makes otherwise identical deterministic replicas disagree.  This repair
    uses only noise-off curves: require every channel to have a positive code
    jump across the same adjacent margin pair, then choose the such boundary
    closest to zero.  Per-channel midpoint values remove static code offsets;
    the latent transition remains common.
    """

    clean = np.asarray(clean_observations, dtype=np.float64)
    if clean.ndim == 3:
        clean = clean.mean(axis=0)
    margins = np.asarray(margins, dtype=np.float64)
    if clean.ndim != 2 or clean.shape[0] != margins.size:
        raise ValueError("clean observations and margin sweep dimensions differ")
    differences = np.diff(clean, axis=0)
    if np.any(differences < 0):
        raise ValueError("noise-off output curves must be non-decreasing")
    upper_indices = np.flatnonzero(np.min(differences, axis=1) > 0) + 1
    if not upper_indices.size:
        raise ValueError("no adjacent margin pair has a strict code jump on every channel")

    def candidate_key(index: int) -> tuple[float, int, int]:
        boundary = float((margins[index - 1] + margins[index]) / 2.0)
        # A positive-side tie break keeps zero on the deterministic low side.
        return (abs(boundary), int(boundary < 0), int(index))

    upper_index = min((int(item) for item in upper_indices), key=candidate_key)
    lower_index = upper_index - 1
    thresholds = (clean[lower_index] + clean[upper_index]) / 2.0
    bits = threshold_events(clean[None], thresholds)[0]
    deterministic_columns_identical = bool(np.all(bits == bits[:, :1]))
    metadata = {
        "rule": "nearest_to_zero_strict_common_noiseoff_code_transition",
        "lower_index": lower_index,
        "upper_index": upper_index,
        "lower_margin": float(margins[lower_index]),
        "upper_margin": float(margins[upper_index]),
        "latent_boundary": float((margins[lower_index] + margins[upper_index]) / 2.0),
        "minimum_channel_code_jump": float(np.min(differences[lower_index])),
        "candidate_upper_indices": upper_indices.astype(int).tolist(),
        "deterministic_columns_identical": deterministic_columns_identical,
    }
    if not deterministic_columns_identical:
        raise ValueError("calibrated deterministic replica events still differ across channels")
    return thresholds, metadata


def threshold_events(raw: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    value = np.asarray(raw, dtype=np.float64)
    threshold = np.asarray(thresholds, dtype=np.float64)
    if value.shape[-1] != threshold.size:
        raise ValueError("threshold width differs from raw output width")
    return value > threshold.reshape((1,) * (value.ndim - 1) + (-1,))


def random_replica_groups(channels: int, replicas: int, *, seed: int) -> np.ndarray:
    if channels <= 0 or replicas <= 0 or channels % replicas:
        raise ValueError("channels must be a positive multiple of replicas")
    permutation = np.random.default_rng(seed).permutation(channels)
    return permutation.reshape(channels // replicas, replicas)


def residual_correlation(raw: np.ndarray) -> np.ndarray:
    """Correlation after removing the per-margin mean from every channel."""

    value = np.asarray(raw, dtype=np.float64)
    if value.ndim != 3:
        raise ValueError("raw observations must have shape [shots,levels,channels]")
    residual = value - value.mean(axis=0, keepdims=True)
    flat = residual.reshape(-1, residual.shape[-1])
    centered = flat - flat.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.sum(centered * centered, axis=0))
    denominator = np.outer(scale, scale)
    correlation = np.divide(
        centered.T @ centered,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    np.fill_diagonal(correlation, 1.0)
    return np.clip(correlation, -1.0, 1.0)


def grouping_correlation_objective(correlation: np.ndarray, groups: np.ndarray) -> float:
    correlation = np.asarray(correlation, dtype=np.float64)
    groups = np.asarray(groups, dtype=np.int64)
    values: list[float] = []
    for group in groups:
        for first in range(group.size):
            for second in range(first + 1, group.size):
                values.append(abs(float(correlation[group[first], group[second]])))
    return float(np.mean(values)) if values else 0.0


def low_correlation_replica_groups(correlation: np.ndarray, replicas: int) -> np.ndarray:
    """Deterministic disjoint grouping using calibration-only correlations."""

    correlation = np.asarray(correlation, dtype=np.float64)
    if correlation.ndim != 2 or correlation.shape[0] != correlation.shape[1]:
        raise ValueError("correlation must be square")
    channels = correlation.shape[0]
    if replicas <= 0 or channels % replicas:
        raise ValueError("channels must divide evenly into replica groups")
    remaining = set(range(channels))
    groups: list[list[int]] = []
    while remaining:
        candidates = sorted(remaining)
        seed = min(
            candidates,
            key=lambda channel: (
                float(np.mean(np.abs(correlation[channel, candidates]))),
                channel,
            ),
        )
        group = [seed]
        remaining.remove(seed)
        while len(group) < replicas:
            candidate = min(
                sorted(remaining),
                key=lambda channel: (
                    float(np.mean(np.abs(correlation[channel, group]))),
                    float(np.max(np.abs(correlation[channel, group]))),
                    channel,
                ),
            )
            group.append(candidate)
            remaining.remove(candidate)
        groups.append(group)
    result = np.asarray(groups, dtype=np.int64)
    if sorted(result.reshape(-1).tolist()) != list(range(channels)):
        raise AssertionError("replica grouping did not form a partition")
    return result


def population_counts(events: np.ndarray, groups: np.ndarray) -> np.ndarray:
    bits = np.asarray(events, dtype=bool)
    groups = np.asarray(groups, dtype=np.int64)
    if bits.ndim != 3:
        raise ValueError("events must have shape [shots,levels,channels]")
    if groups.ndim != 2:
        raise ValueError("groups must have shape [groups,replicas]")
    if groups.min() < 0 or groups.max() >= bits.shape[-1]:
        raise ValueError("replica group references an unavailable channel")
    return bits[:, :, groups].sum(axis=-1, dtype=np.int16)


def count_mutual_information(counts: np.ndarray, *, replicas: int) -> np.ndarray:
    """Plug-in I(U;C) in bits, treating swept U levels as equiprobable."""

    value = np.asarray(counts, dtype=np.int64)
    if value.ndim != 3:
        raise ValueError("counts must have shape [shots,levels,groups]")
    shots, levels, groups = value.shape
    if value.min() < 0 or value.max() > replicas:
        raise ValueError("population count lies outside [0,R]")
    result = np.zeros(groups, dtype=np.float64)
    for group in range(groups):
        joint = np.zeros((levels, replicas + 1), dtype=np.float64)
        for level in range(levels):
            joint[level] = np.bincount(
                value[:, level, group], minlength=replicas + 1
            ) / float(shots * levels)
        p_u = joint.sum(axis=1, keepdims=True)
        p_c = joint.sum(axis=0, keepdims=True)
        denominator = p_u @ p_c
        valid = (joint > 0) & (denominator > 0)
        result[group] = float(np.sum(joint[valid] * np.log2(joint[valid] / denominator[valid])))
    return result


def effective_count_levels(
    counts: np.ndarray,
    *,
    replicas: int,
    minimum_peak_probability: float = 0.05,
) -> np.ndarray:
    value = np.asarray(counts, dtype=np.int64)
    if value.ndim != 3:
        raise ValueError("counts must have shape [shots,levels,groups]")
    shots, levels, groups = value.shape
    result = np.zeros(groups, dtype=np.int64)
    for group in range(groups):
        peaks = []
        for count in range(replicas + 1):
            per_level = np.mean(value[:, :, group] == count, axis=0)
            peaks.append(float(per_level.max()))
        result[group] = sum(peak >= minimum_peak_probability for peak in peaks)
    return result


def count_curve_metrics(counts: np.ndarray, *, replicas: int) -> dict[str, Any]:
    value = np.asarray(counts, dtype=np.float64)
    if value.ndim != 3:
        raise ValueError("counts must have shape [shots,levels,groups]")
    curves = value.mean(axis=0) / float(replicas)
    differences = np.diff(curves, axis=0)
    monotonic_fraction = np.mean(differences >= -1e-12, axis=0)
    levels = np.arange(curves.shape[0], dtype=np.float64)
    correlations = np.zeros(curves.shape[1], dtype=np.float64)
    for group in range(curves.shape[1]):
        if float(np.std(curves[:, group])) > 0:
            correlations[group] = float(np.corrcoef(levels, curves[:, group])[0, 1])
    return {
        "curves": curves,
        "monotonic_fraction": monotonic_fraction,
        "level_correlation": correlations,
    }


def _isotonic_non_decreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    blocks: list[dict[str, float | int]] = []
    for index, (value, weight) in enumerate(zip(values, weights)):
        blocks.append(
            {
                "start": index,
                "end": index,
                "weight": max(float(weight), 1e-12),
                "mean": float(value),
            }
        )
        while len(blocks) >= 2 and float(blocks[-2]["mean"]) > float(blocks[-1]["mean"]):
            right = blocks.pop()
            left = blocks.pop()
            total = float(left["weight"]) + float(right["weight"])
            blocks.append(
                {
                    "start": int(left["start"]),
                    "end": int(right["end"]),
                    "weight": total,
                    "mean": (
                        float(left["mean"]) * float(left["weight"])
                        + float(right["mean"]) * float(right["weight"])
                    )
                    / total,
                }
            )
    result = np.empty_like(values)
    for block in blocks:
        result[int(block["start"]) : int(block["end"]) + 1] = float(block["mean"])
    return result


def fit_count_reconstruction(
    counts: np.ndarray,
    margins: np.ndarray,
    *,
    replicas: int,
) -> np.ndarray:
    value = np.asarray(counts, dtype=np.int64)
    margins = np.asarray(margins, dtype=np.float64)
    if value.ndim != 3 or value.shape[1] != margins.size:
        raise ValueError("counts and margin sweep dimensions differ")
    groups = value.shape[2]
    lookup = np.empty((groups, replicas + 1), dtype=np.float64)
    targets = np.broadcast_to(margins[None, :, None], value.shape)
    for group in range(groups):
        means = np.full(replicas + 1, np.nan, dtype=np.float64)
        weights = np.zeros(replicas + 1, dtype=np.float64)
        for count in range(replicas + 1):
            mask = value[:, :, group] == count
            weights[count] = float(mask.sum())
            if mask.any():
                means[count] = float(targets[:, :, group][mask].mean())
        observed = np.flatnonzero(np.isfinite(means))
        if not observed.size:
            raise ValueError("population group has no observed count states")
        missing = np.flatnonzero(~np.isfinite(means))
        means[missing] = np.interp(missing, observed, means[observed])
        lookup[group] = _isotonic_non_decreasing(means, np.maximum(weights, 1.0))
    return lookup


def reconstruction_mse(
    counts: np.ndarray,
    margins: np.ndarray,
    lookup: np.ndarray,
) -> np.ndarray:
    value = np.asarray(counts, dtype=np.int64)
    margins = np.asarray(margins, dtype=np.float64)
    lookup = np.asarray(lookup, dtype=np.float64)
    if value.ndim != 3 or value.shape[1] != margins.size or value.shape[2] != lookup.shape[0]:
        raise ValueError("count, margin and lookup dimensions differ")
    result = np.empty(value.shape[2], dtype=np.float64)
    target = margins.reshape(1, -1)
    for group in range(value.shape[2]):
        prediction = lookup[group][value[:, :, group]]
        result[group] = float(np.mean((prediction - target) ** 2))
    return result


def paired_bootstrap_interval(
    differences: np.ndarray,
    *,
    seed: int,
    samples: int = 10000,
) -> dict[str, float]:
    value = np.asarray(differences, dtype=np.float64).reshape(-1)
    if not value.size:
        raise ValueError("bootstrap requires at least one paired difference")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, value.size, size=(samples, value.size))
    means = value[indices].mean(axis=1)
    return {
        "mean": float(value.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def summarize_population_method(
    counts_calibration: np.ndarray,
    counts_evaluation: np.ndarray,
    margins: np.ndarray,
    *,
    replicas: int,
) -> dict[str, Any]:
    lookup = fit_count_reconstruction(
        counts_calibration,
        margins,
        replicas=replicas,
    )
    mutual_information = count_mutual_information(counts_evaluation, replicas=replicas)
    mse = reconstruction_mse(counts_evaluation, margins, lookup)
    effective = effective_count_levels(counts_evaluation, replicas=replicas)
    curve = count_curve_metrics(counts_evaluation, replicas=replicas)
    return {
        "lookup": lookup.tolist(),
        "mutual_information_bits_by_group": mutual_information.tolist(),
        "mutual_information_bits_mean": float(mutual_information.mean()),
        "mutual_information_bits_median": float(np.median(mutual_information)),
        "reconstruction_mse_by_group": mse.tolist(),
        "reconstruction_mse_mean": float(mse.mean()),
        "reconstruction_mse_median": float(np.median(mse)),
        "effective_count_levels_by_group": effective.tolist(),
        "effective_count_levels_median": float(np.median(effective)),
        "effective_count_levels_minimum": int(effective.min()),
        "mean_count_fraction_curve_by_group": curve["curves"].tolist(),
        "monotonic_fraction_by_group": curve["monotonic_fraction"].tolist(),
        "monotonic_fraction_mean": float(np.mean(curve["monotonic_fraction"])),
        "level_correlation_by_group": curve["level_correlation"].tolist(),
        "level_correlation_mean": float(np.mean(curve["level_correlation"])),
    }
