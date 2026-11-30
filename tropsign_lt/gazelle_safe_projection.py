"""Finite feasible-line projection for strict-safe Gazelle adaptation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor


def indices_sha256(indices: Sequence[int]) -> str:
    payload = ",".join(str(int(index)) for index in indices).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def class_balanced_excluding(
    labels: Tensor,
    *,
    count: int,
    seed: int,
    excluded: Sequence[int] = (),
) -> list[int]:
    """Select a deterministic class-balanced subset outside ``excluded``."""

    labels = labels.detach().cpu().to(torch.long).reshape(-1)
    excluded_set = {int(index) for index in excluded}
    available = [index for index in range(labels.numel()) if index not in excluded_set]
    if count <= 0 or count > len(available):
        raise ValueError("selection count exceeds available labels")
    classes = sorted(int(value) for value in torch.unique(labels).tolist())
    generator = torch.Generator().manual_seed(int(seed))
    groups: dict[int, list[int]] = {}
    for class_id in classes:
        candidates = [index for index in available if int(labels[index]) == class_id]
        if not candidates:
            raise ValueError(f"class {class_id} has no available candidate")
        order = torch.randperm(len(candidates), generator=generator).tolist()
        groups[class_id] = [candidates[position] for position in order]
    positions = {class_id: 0 for class_id in classes}
    selected: list[int] = []
    while len(selected) < count:
        progressed = False
        for class_id in classes:
            position = positions[class_id]
            if position >= len(groups[class_id]):
                continue
            selected.append(groups[class_id][position])
            positions[class_id] = position + 1
            progressed = True
            if len(selected) == count:
                break
        if not progressed:
            raise RuntimeError("class-balanced selection exhausted")
    return selected


def class_counts(labels: Tensor, indices: Sequence[int]) -> dict[str, int]:
    counts = Counter(int(labels[int(index)]) for index in indices)
    return {str(key): int(value) for key, value in sorted(counts.items())}


def interpolate_state_dict(
    source: Mapping[str, Tensor],
    endpoint: Mapping[str, Tensor],
    alpha: float,
) -> dict[str, Tensor]:
    """Interpolate floating state while preserving equal integer buffers."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0,1]")
    if source.keys() != endpoint.keys():
        raise ValueError("state dictionaries have different keys")
    result: dict[str, Tensor] = {}
    for name, source_value in source.items():
        endpoint_value = endpoint[name]
        if source_value.shape != endpoint_value.shape:
            raise ValueError(f"state shape differs for {name}")
        if source_value.is_floating_point():
            result[name] = source_value + float(alpha) * (
                endpoint_value - source_value
            )
        else:
            if not torch.equal(source_value, endpoint_value):
                raise ValueError(f"integer buffer differs for {name}")
            result[name] = source_value.clone()
    return result


def true_class_margin(logits: Tensor, labels: Tensor) -> Tensor:
    if logits.ndim != 2 or labels.ndim != 1:
        raise ValueError("logits/labels must be [B,C] and [B]")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError("logits/labels batch differs")
    true = logits.gather(1, labels[:, None]).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, labels[:, None], float("-inf"))
    return true - masked.max(dim=1).values


def paired_prediction_counts(
    source_predictions: Tensor,
    candidate_predictions: Tensor,
    labels: Tensor,
) -> dict[str, int]:
    source_predictions = source_predictions.reshape(-1).cpu()
    candidate_predictions = candidate_predictions.reshape(-1).cpu()
    labels = labels.reshape(-1).cpu()
    if not (
        source_predictions.shape == candidate_predictions.shape == labels.shape
    ):
        raise ValueError("paired predictions have different shapes")
    source_correct = source_predictions == labels
    candidate_correct = candidate_predictions == labels
    return {
        "samples": int(labels.numel()),
        "source_correct": int(source_correct.sum().item()),
        "candidate_correct": int(candidate_correct.sum().item()),
        "recoveries": int((~source_correct & candidate_correct).sum().item()),
        "regressions": int((source_correct & ~candidate_correct).sum().item()),
        "prediction_changes": int(
            (source_predictions != candidate_predictions).sum().item()
        ),
    }


@dataclass(frozen=True)
class ProjectionSelection:
    alpha: float
    robust_correct: float
    robust_gain: float
    strict_correct: int
    fallback_to_source: bool
    feasible_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "robust_correct": self.robust_correct,
            "robust_gain": self.robust_gain,
            "strict_correct": self.strict_correct,
            "fallback_to_source": self.fallback_to_source,
            "feasible_count": self.feasible_count,
        }


def select_projection_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_robust_correct: float,
    minimum_robust_gain: float,
) -> ProjectionSelection:
    """Choose the best feasible row, otherwise return the source row."""

    if minimum_robust_gain < 0.0:
        raise ValueError("minimum robust gain must be non-negative")
    feasible = [row for row in rows if bool(row["feasible"])]
    if not feasible:
        raise ValueError("alpha grid has no feasible source row")
    source_rows = [row for row in rows if float(row["alpha"]) == 0.0]
    if len(source_rows) != 1 or not bool(source_rows[0]["feasible"]):
        raise ValueError("alpha zero must be the unique feasible source row")
    best = max(
        feasible,
        key=lambda row: (
            float(row["selection_robust_correct"]),
            int(row["selection_strict_correct"]),
            -float(row["alpha"]),
        ),
    )
    gain = float(best["selection_robust_correct"]) - float(source_robust_correct)
    fallback = gain < float(minimum_robust_gain)
    selected = source_rows[0] if fallback else best
    return ProjectionSelection(
        alpha=float(selected["alpha"]),
        robust_correct=float(selected["selection_robust_correct"]),
        robust_gain=float(selected["selection_robust_correct"])
        - float(source_robust_correct),
        strict_correct=int(selected["selection_strict_correct"]),
        fallback_to_source=bool(fallback),
        feasible_count=len(feasible),
    )
