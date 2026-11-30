from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NoiseLiftR32Spec:
    """Independent scalar NoiseLift contract with one 32-replica population."""

    k_dimension: int = 8
    replicas: int = 32
    input_bits: int = 4
    margin_minimum: int = -20
    margin_maximum: int = 20
    center_total: int = 20

    def __post_init__(self) -> None:
        if self.k_dimension != 8:
            raise ValueError("the Gazelle scalar primitive must use K=8")
        if self.replicas != 32:
            raise ValueError("the independent mechanism contract freezes R=32")
        if self.input_bits != 4:
            raise ValueError("the independent mechanism contract freezes uint4")
        if self.margin_maximum < self.margin_minimum:
            raise ValueError("invalid margin interval")
        if self.margin_minimum + self.center_total < 0:
            raise ValueError("the lowest unsigned input total is negative")
        largest_total = self.margin_maximum + self.center_total
        if largest_total > self.k_dimension * (2**self.input_bits - 1):
            raise ValueError("the highest unsigned input total exceeds the codebook")

    @property
    def margins(self) -> np.ndarray:
        return np.arange(self.margin_minimum, self.margin_maximum + 1, dtype=np.float64)

    @property
    def levels(self) -> int:
        return self.margin_maximum - self.margin_minimum + 1


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def build_r32_scalar_problem(
    spec: NoiseLiftR32Spec = NoiseLiftR32Spec(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 41 exact integer margins with 32 bit-identical output columns.

    A requested unsigned total is spread as evenly as possible over K=8.  The
    construction is elementwise non-decreasing and keeps every uint4 code at or
    below five for the frozen [-20,20] interval.
    """

    margins = spec.margins
    totals = margins.astype(np.int64) + spec.center_total
    inputs = np.zeros((1, spec.levels, spec.k_dimension), dtype=np.int32)
    increment_order = np.asarray([0, 4, 2, 6, 1, 5, 3, 7], dtype=np.int64)
    for level, total in enumerate(totals.tolist()):
        quotient, remainder = divmod(int(total), spec.k_dimension)
        inputs[0, level] = quotient
        inputs[0, level, increment_order[:remainder]] += 1
    base_weight = np.ones(spec.k_dimension, dtype=np.int32)
    weights = np.repeat(base_weight[:, None], spec.replicas, axis=1)[None]
    assert_exact_integer_weight_codes(weights, replicas=spec.replicas)
    observed = inputs[0].astype(np.int64) @ base_weight.astype(np.int64)
    if not np.array_equal(observed - spec.center_total, margins.astype(np.int64)):
        raise AssertionError("the uint4 construction does not realize the frozen margins")
    return inputs, weights, margins


def assert_exact_integer_weight_codes(weights: np.ndarray, *, replicas: int = 32) -> None:
    value = np.asarray(weights)
    if value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != replicas:
        raise ValueError(f"weights must have shape [1,K,{replicas}]")
    if value.dtype.kind not in "iu":
        raise ValueError("the primitive requires integer weight codes")
    reference = np.repeat(value[:, :, :1], replicas, axis=2)
    if not np.array_equal(value, reference):
        raise ValueError("all physical columns must have exactly identical integer codes")


def fit_affine_channel_calibration(
    clean_raw: np.ndarray,
    margins: np.ndarray,
    thresholds: np.ndarray,
) -> dict[str, np.ndarray]:
    clean = np.asarray(clean_raw, dtype=np.float64)
    if clean.ndim == 3:
        clean = clean.mean(axis=0)
    margins = np.asarray(margins, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if clean.ndim != 2 or clean.shape[0] != margins.size:
        raise ValueError("clean raw curves and margins differ")
    if thresholds.shape != (clean.shape[1],):
        raise ValueError("threshold width differs from output channels")
    centered_margin = margins - margins.mean()
    denominator = float(np.sum(centered_margin**2))
    gains = centered_margin @ (clean - clean.mean(axis=0, keepdims=True)) / denominator
    if np.any(gains <= 0.0):
        raise ValueError("every calibrated output channel must have positive gain")
    intercepts = clean.mean(axis=0) - gains * margins.mean()
    normalized_clean = (clean - thresholds.reshape(1, -1)) / gains.reshape(1, -1)
    return {
        "gain": gains,
        "intercept": intercepts,
        "threshold_raw": thresholds,
        "normalized_clean": normalized_clean,
    }


def threshold_bits(raw: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    value = np.asarray(raw, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if value.shape[-1] != thresholds.size:
        raise ValueError("threshold width differs from raw observations")
    return value > thresholds.reshape((1,) * (value.ndim - 1) + (-1,))


def population_count(bits: np.ndarray) -> np.ndarray:
    value = np.asarray(bits, dtype=bool)
    if value.ndim != 3:
        raise ValueError("bits must have shape [observations,levels,replicas]")
    return value.sum(axis=2, dtype=np.int16)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman_rho(first: np.ndarray, second: np.ndarray) -> float:
    first_rank = _average_ranks(first)
    second_rank = _average_ranks(second)
    if float(first_rank.std()) == 0.0 or float(second_rank.std()) == 0.0:
        return 0.0
    return float(np.corrcoef(first_rank, second_rank)[0, 1])


def channel_transfer_metrics(bits: np.ndarray, margins: np.ndarray) -> dict[str, Any]:
    value = np.asarray(bits, dtype=bool)
    margins = np.asarray(margins, dtype=np.float64)
    if value.ndim != 3 or value.shape[1] != margins.size:
        raise ValueError("bit observations and margins differ")
    probabilities = value.mean(axis=0)
    rho = np.asarray(
        [spearman_rho(margins, probabilities[:, channel]) for channel in range(value.shape[2])],
        dtype=np.float64,
    )
    return {
        "firing_probability_by_margin_and_channel": probabilities,
        "spearman_rho_by_channel": rho,
    }


def count_mutual_information(counts: np.ndarray, *, replicas: int = 32) -> float:
    value = np.asarray(counts, dtype=np.int64)
    if value.ndim != 2:
        raise ValueError("counts must have shape [observations,levels]")
    if value.min() < 0 or value.max() > replicas:
        raise ValueError("population count lies outside [0,R]")
    observations, levels = value.shape
    joint = np.zeros((levels, replicas + 1), dtype=np.float64)
    for level in range(levels):
        joint[level] = np.bincount(value[:, level], minlength=replicas + 1)
    joint /= float(observations * levels)
    p_u = joint.sum(axis=1, keepdims=True)
    p_c = joint.sum(axis=0, keepdims=True)
    denominator = p_u @ p_c
    valid = (joint > 0.0) & (denominator > 0.0)
    return float(np.sum(joint[valid] * np.log2(joint[valid] / denominator[valid])))


def estimate_permutation_bias(
    counts: np.ndarray,
    *,
    replicas: int,
    seed: int,
    permutations: int,
) -> dict[str, float]:
    value = np.asarray(counts, dtype=np.int64)
    if permutations <= 0:
        raise ValueError("permutation count must be positive")
    rng = np.random.default_rng(seed)
    flattened = value.reshape(-1)
    null_values = np.empty(permutations, dtype=np.float64)
    for index in range(permutations):
        shuffled = rng.permutation(flattened).reshape(value.shape)
        null_values[index] = count_mutual_information(shuffled, replicas=replicas)
    return {
        "mean": float(null_values.mean()),
        "ci95_low": float(np.quantile(null_values, 0.025)),
        "ci95_high": float(np.quantile(null_values, 0.975)),
    }


def bootstrap_corrected_mutual_information(
    counts: np.ndarray,
    *,
    replicas: int,
    null_bias: float,
    seed: int,
    samples: int,
) -> dict[str, Any]:
    value = np.asarray(counts, dtype=np.int64)
    if value.ndim != 2 or samples <= 0:
        raise ValueError("bootstrap expects a count matrix and positive sample count")
    rng = np.random.default_rng(seed)
    observations, levels = value.shape
    source = value.T
    estimates = np.empty(samples, dtype=np.float64)
    for sample in range(samples):
        indices = rng.integers(0, observations, size=(levels, observations))
        resampled = np.take_along_axis(source, indices, axis=1).T
        estimates[sample] = max(
            0.0,
            count_mutual_information(resampled, replicas=replicas) - float(null_bias),
        )
    plugin = count_mutual_information(value, replicas=replicas)
    corrected = max(0.0, plugin - float(null_bias))
    percentile_low = float(np.quantile(estimates, 0.025))
    percentile_high = float(np.quantile(estimates, 0.975))
    # Resampling a finite empirical conditional table can raise plug-in MI by
    # reducing its support.  A basic bootstrap interval reflects the estimate
    # around the original point instead of treating that upward shift as signal.
    basic_low = max(0.0, 2.0 * corrected - percentile_high)
    basic_high = max(basic_low, 2.0 * corrected - percentile_low)
    return {
        "plugin_bits": plugin,
        "permutation_null_bias_bits": float(null_bias),
        "bias_corrected_bits": corrected,
        "bootstrap_ci95_low": basic_low,
        "bootstrap_ci95_high": basic_high,
        "bootstrap_percentile_ci95_low": percentile_low,
        "bootstrap_percentile_ci95_high": percentile_high,
        "bootstrap_samples": int(samples),
        "bootstrap_distribution": estimates,
    }


def _isotonic_non_decreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    blocks: list[dict[str, float | int]] = []
    for index, (value, weight) in enumerate(zip(values, weights)):
        blocks.append(
            {"start": index, "end": index, "weight": max(float(weight), 1e-12), "mean": float(value)}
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


def fit_population_lookup(
    calibration_counts: np.ndarray,
    margins: np.ndarray,
    *,
    replicas: int = 32,
) -> np.ndarray:
    counts = np.asarray(calibration_counts, dtype=np.int64)
    margins = np.asarray(margins, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[1] != margins.size:
        raise ValueError("count calibration and margins differ")
    targets = np.broadcast_to(margins.reshape(1, -1), counts.shape)
    means = np.full(replicas + 1, np.nan, dtype=np.float64)
    weights = np.zeros(replicas + 1, dtype=np.float64)
    for count in range(replicas + 1):
        mask = counts == count
        weights[count] = float(mask.sum())
        if mask.any():
            means[count] = float(targets[mask].mean())
    observed = np.flatnonzero(np.isfinite(means))
    if not observed.size:
        raise ValueError("no population levels were observed")
    missing = np.flatnonzero(~np.isfinite(means))
    means[missing] = np.interp(missing, observed, means[observed])
    return _isotonic_non_decreasing(means, np.maximum(weights, 1.0))


def reconstruction_metrics(
    evaluation_counts: np.ndarray,
    margins: np.ndarray,
    lookup: np.ndarray,
) -> dict[str, float]:
    counts = np.asarray(evaluation_counts, dtype=np.int64)
    margins = np.asarray(margins, dtype=np.float64)
    lookup = np.asarray(lookup, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[1] != margins.size:
        raise ValueError("count evaluation and margins differ")
    prediction = lookup[counts]
    target = margins.reshape(1, -1)
    error = prediction - target
    return {
        "mae": float(np.mean(np.abs(error))),
        "mse": float(np.mean(error**2)),
    }


def stable_count_levels(
    counts: np.ndarray,
    *,
    replicas: int = 32,
    minimum_peak_probability: float = 0.05,
) -> int:
    value = np.asarray(counts, dtype=np.int64)
    if value.ndim != 2:
        raise ValueError("counts must have shape [observations,levels]")
    used = 0
    for count in range(replicas + 1):
        conditional = np.mean(value == count, axis=0)
        used += int(float(conditional.max()) >= minimum_peak_probability)
    return used


def conditional_count_histogram(counts: np.ndarray, *, replicas: int = 32) -> np.ndarray:
    value = np.asarray(counts, dtype=np.int64)
    if value.ndim != 2:
        raise ValueError("counts must have shape [observations,levels]")
    result = np.zeros((value.shape[1], replicas + 1), dtype=np.float64)
    for level in range(value.shape[1]):
        result[level] = np.bincount(value[:, level], minlength=replicas + 1)
    return result / float(value.shape[0])


def residual_correlation(raw: np.ndarray) -> np.ndarray:
    value = np.asarray(raw, dtype=np.float64)
    if value.ndim != 3:
        raise ValueError("raw observations must have shape [observations,levels,channels]")
    residual = value - value.mean(axis=0, keepdims=True)
    flat = residual.reshape(-1, residual.shape[-1])
    centered = flat - flat.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.sum(centered * centered, axis=0))
    denominator = np.outer(scale, scale)
    correlation = np.divide(
        centered.T @ centered,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0.0,
    )
    np.fill_diagonal(correlation, np.where(scale > 0.0, 1.0, 0.0))
    return np.clip(correlation, -1.0, 1.0)


def raw_integer_histogram(raw: np.ndarray) -> dict[str, Any]:
    value = np.asarray(raw)
    unique, counts = np.unique(value, return_counts=True)
    return {
        "values": unique.astype(int).tolist(),
        "counts": counts.astype(int).tolist(),
        "minimum": int(value.min()),
        "maximum": int(value.max()),
        "mean": float(value.mean()),
        "standard_deviation": float(value.std()),
    }


def ideal_uniform_adc(margins: np.ndarray, *, bits: int) -> dict[str, float]:
    values = np.asarray(margins, dtype=np.float64)
    codes = np.rint(
        (values - values.min()) / (values.max() - values.min()) * (2**bits - 1)
    )
    reconstructed = values.min() + codes / float(2**bits - 1) * (
        values.max() - values.min()
    )
    error = reconstructed - values
    probabilities = np.bincount(codes.astype(np.int64)) / float(values.size)
    nonzero = probabilities > 0.0
    return {
        "mae": float(np.mean(np.abs(error))),
        "mse": float(np.mean(error**2)),
        "mutual_information_bits": float(
            -np.sum(probabilities[nonzero] * np.log2(probabilities[nonzero]))
        ),
    }
