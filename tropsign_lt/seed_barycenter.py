"""Permutation-invariant parameter barycenters for matched model replicas."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
from torch import Tensor


def normalized_weights(count: int, weights: Sequence[float] | None = None) -> list[float]:
    if count <= 0:
        raise ValueError("state count must be positive")
    values = [1.0 / count] * count if weights is None else [float(x) for x in weights]
    if len(values) != count:
        raise ValueError("weight count differs from state count")
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("barycenter weights must be finite and non-negative")
    total = sum(values)
    if total <= 0.0:
        raise ValueError("barycenter weights sum to zero")
    return [value / total for value in values]


def state_dict_barycenter(
    states: Sequence[Mapping[str, Tensor]],
    *,
    weights: Sequence[float] | None = None,
) -> dict[str, Tensor]:
    """Return the weighted Euclidean Fréchet mean of compatible states."""

    if not states:
        raise ValueError("at least one state is required")
    coefficients = normalized_weights(len(states), weights)
    keys = states[0].keys()
    if any(state.keys() != keys for state in states[1:]):
        raise ValueError("state dictionaries have different keys")
    result: dict[str, Tensor] = {}
    for name in keys:
        values = [state[name].detach().cpu() for state in states]
        reference = values[0]
        if any(value.shape != reference.shape for value in values[1:]):
            raise ValueError(f"state shape differs for {name}")
        if any(value.dtype != reference.dtype for value in values[1:]):
            raise ValueError(f"state dtype differs for {name}")
        if reference.is_floating_point():
            accumulator = torch.zeros_like(reference, dtype=torch.float64)
            for coefficient, value in zip(coefficients, values):
                accumulator.add_(value.to(torch.float64), alpha=coefficient)
            result[name] = accumulator.to(reference.dtype)
        else:
            if any(not torch.equal(reference, value) for value in values[1:]):
                raise ValueError(f"non-floating state differs for {name}")
            result[name] = reference.clone()
    return result


def floating_state_l2(
    left: Mapping[str, Tensor], right: Mapping[str, Tensor]
) -> float:
    if left.keys() != right.keys():
        raise ValueError("state dictionaries have different keys")
    squared = 0.0
    for name, left_value in left.items():
        right_value = right[name]
        if left_value.shape != right_value.shape:
            raise ValueError(f"state shape differs for {name}")
        if left_value.is_floating_point():
            delta = left_value.detach().cpu().to(torch.float64) - right_value.detach().cpu().to(
                torch.float64
            )
            squared += float(delta.square().sum().item())
    return math.sqrt(squared)


def frechet_objective(
    center: Mapping[str, Tensor], states: Sequence[Mapping[str, Tensor]]
) -> float:
    return sum(floating_state_l2(center, state) ** 2 for state in states)
