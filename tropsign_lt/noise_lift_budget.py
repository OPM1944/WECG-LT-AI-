from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable

import numpy as np

from .noise_lift_r32 import residual_correlation


@dataclass(frozen=True)
class NoiseLiftBudgetSpec:
    """Frozen offline compression audit over one existing R=32 capture."""

    total_channels: int = 32
    budgets: tuple[int, ...] = (32, 16, 8, 4)
    calibration_observations: int = 32
    evaluation_observations: int = 32
    random_subset_draws: int = 128
    random_subset_seed: int = 1607160947

    def __post_init__(self) -> None:
        if self.total_channels <= 0:
            raise ValueError("total channel count must be positive")
        if not self.budgets:
            raise ValueError("at least one replica budget is required")
        if tuple(sorted(self.budgets, reverse=True)) != self.budgets:
            raise ValueError("replica budgets must be strictly descending")
        if len(set(self.budgets)) != len(self.budgets):
            raise ValueError("replica budgets must be unique")
        if any(budget <= 0 or budget > self.total_channels for budget in self.budgets):
            raise ValueError("replica budget lies outside the available channels")
        if self.calibration_observations <= 0 or self.evaluation_observations <= 0:
            raise ValueError("calibration and evaluation splits must be non-empty")
        if self.random_subset_draws <= 0:
            raise ValueError("random subset draw count must be positive")


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def mean_absolute_offdiagonal(correlation: np.ndarray, indices: Iterable[int]) -> float:
    value = np.asarray(correlation, dtype=np.float64)
    selected = np.asarray(tuple(int(index) for index in indices), dtype=np.int64)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError("correlation must be a square matrix")
    if selected.size <= 1:
        return 0.0
    if selected.min() < 0 or selected.max() >= value.shape[0]:
        raise ValueError("channel index lies outside the correlation matrix")
    block = np.abs(value[np.ix_(selected, selected)])
    mask = ~np.eye(selected.size, dtype=bool)
    return float(block[mask].mean())


def greedy_low_correlation_order(calibration_raw: np.ndarray) -> np.ndarray:
    """Return a deterministic nested channel order using calibration only.

    The first channel has the lowest global mean absolute residual correlation.
    Each subsequent channel minimizes, lexicographically, its mean and maximum
    absolute correlation to the already selected channels, then its global mean
    correlation and physical index.  Prefixes therefore define frozen nested
    R=4/8/16/32 mappings without consulting held-out observations.
    """

    raw = np.asarray(calibration_raw)
    if raw.ndim != 3:
        raise ValueError("calibration raw data must have shape [observations,levels,channels]")
    channels = raw.shape[-1]
    correlation = residual_correlation(raw)
    absolute = np.abs(correlation)
    offdiagonal = absolute.copy()
    np.fill_diagonal(offdiagonal, np.nan)
    global_mean = np.nanmean(offdiagonal, axis=1)
    first = min(range(channels), key=lambda index: (float(global_mean[index]), index))
    selected = [first]
    remaining = set(range(channels)) - {first}
    while remaining:
        candidate = min(
            remaining,
            key=lambda index: (
                float(np.mean(absolute[index, selected])),
                float(np.max(absolute[index, selected])),
                float(global_mean[index]),
                index,
            ),
        )
        selected.append(candidate)
        remaining.remove(candidate)
    return np.asarray(selected, dtype=np.int64)


def nested_budget_selections(
    calibration_raw: np.ndarray,
    budgets: Iterable[int],
) -> dict[int, np.ndarray]:
    order = greedy_low_correlation_order(calibration_raw)
    result: dict[int, np.ndarray] = {}
    for budget in budgets:
        count = int(budget)
        if count <= 0 or count > order.size:
            raise ValueError("replica budget lies outside the calibrated order")
        result[count] = np.sort(order[:count])
    return result


def prefix_budget_selections(total_channels: int, budgets: Iterable[int]) -> dict[int, np.ndarray]:
    if total_channels <= 0:
        raise ValueError("total channel count must be positive")
    result: dict[int, np.ndarray] = {}
    for budget in budgets:
        count = int(budget)
        if count <= 0 or count > total_channels:
            raise ValueError("replica budget lies outside the available channels")
        result[count] = np.arange(count, dtype=np.int64)
    return result


def fixed_random_subsets(
    total_channels: int,
    budget: int,
    *,
    draws: int,
    seed: int,
) -> np.ndarray:
    """Build a fixed unique random-subset audit panel without held-out selection."""

    if budget <= 0 or budget > total_channels:
        raise ValueError("invalid random-subset budget")
    if draws <= 0:
        raise ValueError("random-subset draw count must be positive")
    if budget == total_channels:
        return np.arange(total_channels, dtype=np.int64).reshape(1, -1)
    rng = np.random.default_rng(seed)
    unique: set[tuple[int, ...]] = set()
    maximum_attempts = max(draws * 100, 1000)
    attempts = 0
    while len(unique) < draws and attempts < maximum_attempts:
        subset = tuple(sorted(int(item) for item in rng.choice(total_channels, budget, replace=False)))
        unique.add(subset)
        attempts += 1
    if len(unique) != draws:
        raise RuntimeError("could not generate the requested unique random subsets")
    return np.asarray(sorted(unique), dtype=np.int64)


def validate_channel_indices(indices: np.ndarray, *, total_channels: int, budget: int) -> None:
    value = np.asarray(indices, dtype=np.int64)
    if value.shape != (budget,):
        raise ValueError(f"channel mapping must contain exactly {budget} entries")
    if np.unique(value).size != budget:
        raise ValueError("channel mapping contains duplicate physical channels")
    if value.min() < 0 or value.max() >= total_channels:
        raise ValueError("channel mapping lies outside the source capture")


def subset_last_axis(value: np.ndarray, indices: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    selected = np.asarray(indices, dtype=np.int64)
    if array.ndim < 1 or selected.ndim != 1:
        raise ValueError("invalid source array or channel mapping")
    if selected.size == 0 or selected.min() < 0 or selected.max() >= array.shape[-1]:
        raise ValueError("channel mapping lies outside the source array")
    return array[..., selected]


def selection_objective(calibration_raw: np.ndarray, indices: np.ndarray) -> float:
    return mean_absolute_offdiagonal(residual_correlation(calibration_raw), indices)


def quantile_summary(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not array.size:
        raise ValueError("cannot summarize an empty distribution")
    return {
        "minimum": float(array.min()),
        "q05": float(np.quantile(array, 0.05)),
        "median": float(np.median(array)),
        "q95": float(np.quantile(array, 0.95)),
        "maximum": float(array.max()),
        "mean": float(array.mean()),
        "standard_deviation": float(array.std()),
    }
