"""Deterministic sampling and paired statistics for native T1 audits."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

import torch


def indices_sha256(indices: Sequence[int]) -> str:
    payload = ",".join(str(int(index)) for index in indices).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def deterministic_excluding_indices(
    source_count: int,
    selected_count: int,
    *,
    seed: int,
    excluded: Iterable[int] = (),
) -> list[int]:
    if source_count <= 0:
        raise ValueError("source_count must be positive")
    if selected_count <= 0:
        raise ValueError("selected_count must be positive")
    excluded_set = {int(index) for index in excluded}
    if any(index < 0 or index >= source_count for index in excluded_set):
        raise ValueError("excluded index lies outside the source split")
    available = source_count - len(excluded_set)
    if selected_count > available:
        raise ValueError("selected_count exceeds the non-excluded source population")
    generator = torch.Generator().manual_seed(int(seed))
    permutation = torch.randperm(source_count, generator=generator).tolist()
    return [index for index in permutation if index not in excluded_set][:selected_count]


def exact_mcnemar_p(recovered: int, regressed: int) -> float:
    if recovered < 0 or regressed < 0:
        raise ValueError("paired counts must be nonnegative")
    discordant = recovered + regressed
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index)
        for index in range(min(recovered, regressed) + 1)
    ) / float(2**discordant)
    return min(1.0, 2.0 * tail)


def paired_correctness_change(
    baseline_predictions: Sequence[int],
    candidate_predictions: Sequence[int],
    targets: Sequence[int],
) -> dict[str, int | float]:
    if not (
        len(baseline_predictions) == len(candidate_predictions) == len(targets)
    ):
        raise ValueError("paired prediction and target lengths differ")
    recovered = sum(
        int(left != target and right == target)
        for left, right, target in zip(
            baseline_predictions, candidate_predictions, targets
        )
    )
    regressed = sum(
        int(left == target and right != target)
        for left, right, target in zip(
            baseline_predictions, candidate_predictions, targets
        )
    )
    samples = len(targets)
    return {
        "samples": samples,
        "recovered": recovered,
        "regressed": regressed,
        "net_correct": recovered - regressed,
        "top1_delta": (recovered - regressed) / float(samples) if samples else float("nan"),
        "exact_mcnemar_p_two_sided": exact_mcnemar_p(recovered, regressed),
    }


def exact_cluster_signflip_p_one_sided(
    baseline_predictions: Sequence[int],
    trajectory_predictions: Sequence[Sequence[int]],
    targets: Sequence[int],
) -> dict[str, int | float | list[int]]:
    """Exact sample-clustered sign-flip test over repeated noisy trajectories.

    Each sample contributes the number of correct noisy trajectories minus the
    number expected if all trajectories repeated the baseline correctness.
    Sign flips occur once per sample, so trajectories are never treated as
    independent test examples.
    """

    if not trajectory_predictions:
        raise ValueError("at least one noisy trajectory is required")
    samples = len(targets)
    if len(baseline_predictions) != samples:
        raise ValueError("baseline and target lengths differ")
    if any(len(values) != samples for values in trajectory_predictions):
        raise ValueError("trajectory and target lengths differ")
    trajectories = len(trajectory_predictions)
    cluster_deltas: list[int] = []
    for index, target in enumerate(targets):
        baseline_correct = int(baseline_predictions[index] == target)
        noisy_correct = sum(
            int(values[index] == target) for values in trajectory_predictions
        )
        cluster_deltas.append(noisy_correct - trajectories * baseline_correct)

    nonzero = [abs(value) for value in cluster_deltas if value != 0]
    observed_sum = sum(cluster_deltas)
    distribution: dict[int, int] = {0: 1}
    for value in nonzero:
        updated: dict[int, int] = {}
        for total, ways in distribution.items():
            updated[total + value] = updated.get(total + value, 0) + ways
            updated[total - value] = updated.get(total - value, 0) + ways
        distribution = updated
    total_ways = 2 ** len(nonzero)
    upper_ways = sum(ways for total, ways in distribution.items() if total >= observed_sum)
    p_value = upper_ways / float(total_ways)
    return {
        "samples": samples,
        "trajectories": trajectories,
        "cluster_deltas": cluster_deltas,
        "nonzero_clusters": len(nonzero),
        "observed_correctness_sum_delta": observed_sum,
        "mean_top1_delta": observed_sum / float(samples * trajectories),
        "exact_cluster_signflip_p_one_sided": p_value,
    }


def unpack_bit_hex(value: str, *, width: int) -> list[int]:
    expected = (width + 3) // 4
    if len(value) != expected:
        raise ValueError(f"packed bit string must contain {expected} hexadecimal digits")
    integer = int(value, 16)
    return [int((integer >> (width - 1 - index)) & 1) for index in range(width)]


def pack_bit_hex(bits: Sequence[int]) -> str:
    integer = 0
    for value in bits:
        bit = int(value)
        if bit not in (0, 1):
            raise ValueError("bits must contain only zero or one")
        integer = (integer << 1) | bit
    width = (len(bits) + 3) // 4
    return f"{integer:0{width}x}"
