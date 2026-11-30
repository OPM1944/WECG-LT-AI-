"""Evaluation metrics for strict NoiseCode-LT inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor

from .compiled_ltsim import CompiledLTSimModel, CompiledOpticalCodeDecoder
from .metrics import binary_auroc
from .noise_code_inference import SequentialStopConfig, run_noise_code_inference


@dataclass(frozen=True)
class LoaderInference:
    predictions: Tensor
    targets: Tensor
    accepted: Tensor
    unknown_scores: Tensor
    shots: Tensor
    top1_match: Tensor
    margins: Tensor


def infer_loader(
    model: CompiledLTSimModel,
    decoder: CompiledOpticalCodeDecoder,
    loader: Iterable[tuple[Tensor, Tensor]],
    *,
    device: torch.device,
    bit_thresholds: Tensor,
    config: SequentialStopConfig,
) -> LoaderInference:
    predictions: list[Tensor] = []
    targets: list[Tensor] = []
    accepted: list[Tensor] = []
    unknown_scores: list[Tensor] = []
    shots: list[Tensor] = []
    matches: list[Tensor] = []
    margins: list[Tensor] = []
    for x, labels in loader:
        result = run_noise_code_inference(
            model,
            decoder,
            x.to(device, non_blocking=True),
            bit_thresholds=bit_thresholds,
            config=config,
        )
        predictions.append(result.prediction.cpu())
        targets.append(labels.to(torch.long).cpu())
        accepted.append(result.accepted.cpu())
        unknown_scores.append(result.unknown_score.cpu())
        shots.append(result.shots_used.cpu())
        matches.append(result.top1_match.cpu())
        margins.append(result.top2_margin.cpu())
    empty_long = torch.empty(0, dtype=torch.long)
    empty_float = torch.empty(0, dtype=torch.float32)
    empty_bool = torch.empty(0, dtype=torch.bool)
    return LoaderInference(
        predictions=torch.cat(predictions) if predictions else empty_long,
        targets=torch.cat(targets) if targets else empty_long,
        accepted=torch.cat(accepted) if accepted else empty_bool,
        unknown_scores=torch.cat(unknown_scores) if unknown_scores else empty_float,
        shots=torch.cat(shots) if shots else empty_long,
        top1_match=torch.cat(matches) if matches else empty_float,
        margins=torch.cat(margins) if margins else empty_float,
    )


def macro_f1(predictions: Tensor, targets: Tensor, num_classes: int) -> float:
    values: list[float] = []
    for class_id in range(num_classes):
        pred_positive = predictions == class_id
        true_positive_mask = targets == class_id
        tp = int((pred_positive & true_positive_mask).sum().item())
        fp = int((pred_positive & ~true_positive_mask).sum().item())
        fn = int((~pred_positive & true_positive_mask).sum().item())
        denominator = 2 * tp + fp + fn
        values.append(0.0 if denominator == 0 else (2.0 * tp) / denominator)
    return sum(values) / max(len(values), 1)


def fpr_at_tpr95(known_scores: Tensor, unknown_scores: Tensor) -> float:
    if known_scores.numel() == 0 or unknown_scores.numel() == 0:
        return float("nan")
    # Unknown is positive.  The lower 5th percentile of positive scores is the
    # smallest threshold retaining approximately 95% TPR.
    threshold = torch.quantile(unknown_scores.to(torch.float32), 0.05)
    return float((known_scores >= threshold).to(torch.float32).mean().item())


def summarize_known(inference: LoaderInference, *, num_classes: int) -> dict[str, float]:
    samples = int(inference.targets.numel())
    if samples == 0:
        return {
            "samples": 0.0,
            "top1": float("nan"),
            "macro_f1": float("nan"),
            "accepted_fraction": float("nan"),
            "average_shots": float("nan"),
            "p95_shots": float("nan"),
        }
    return {
        "samples": float(samples),
        "top1": float((inference.predictions == inference.targets).to(torch.float32).mean().item()),
        "macro_f1": macro_f1(inference.predictions, inference.targets, num_classes),
        "accepted_fraction": float(inference.accepted.to(torch.float32).mean().item()),
        "average_shots": float(inference.shots.to(torch.float32).mean().item()),
        "p95_shots": float(torch.quantile(inference.shots.to(torch.float32), 0.95).item()),
    }


def summarize_ood(known: LoaderInference, unknown: LoaderInference) -> dict[str, float]:
    if known.unknown_scores.numel() == 0 or unknown.unknown_scores.numel() == 0:
        return {
            "known_samples": float(known.unknown_scores.numel()),
            "unknown_samples": float(unknown.unknown_scores.numel()),
            "auroc": float("nan"),
            "fpr_at_95_tpr": float("nan"),
        }
    scores = torch.cat((known.unknown_scores, unknown.unknown_scores))
    labels = torch.cat(
        (
            torch.zeros_like(known.unknown_scores, dtype=torch.long),
            torch.ones_like(unknown.unknown_scores, dtype=torch.long),
        )
    )
    return {
        "known_samples": float(known.unknown_scores.numel()),
        "unknown_samples": float(unknown.unknown_scores.numel()),
        "auroc": binary_auroc(scores, labels),
        "fpr_at_95_tpr": fpr_at_tpr95(known.unknown_scores, unknown.unknown_scores),
    }
