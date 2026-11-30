"""Reusable proposal metrics for the class-agnostic SignScout localiser."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Iterable

import torch
from torch import Tensor
from PIL import Image

from .sign_scout import box_iou, decode_sign_scout, sign_scout_loss
from .sign_scout_pipeline import detect_source_quadrants
from .tt100k_sign_locator import TT100KSignLocatorDataset


@dataclass(frozen=True)
class SignScoutEvaluation:
    images: int
    ground_truth_objects: int
    predictions: int
    loss: float
    ap50: float
    precision_at_20: float
    recall_at_20: float
    f1_at_20: float
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    mean_best_iou: float
    tiny_recall_lt24: float
    small_recall_24_48: float
    regular_recall_ge48: float
    target_collisions: int
    wall_seconds: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def greedy_match(
    predictions: Tensor,
    ground_truth: Tensor,
    *,
    iou_threshold: float = 0.5,
) -> tuple[Tensor, Tensor, Tensor]:
    """Match score-sorted predictions to unmatched ground-truth boxes."""

    if predictions.ndim != 2 or predictions.shape[1] not in (4, 5):
        raise ValueError("predictions must be [N,4] or [N,5]")
    if ground_truth.ndim != 2 or ground_truth.shape[1] != 4:
        raise ValueError("ground_truth must be [M,4]")
    device = predictions.device
    pred_match = torch.zeros(len(predictions), dtype=torch.bool, device=device)
    gt_match = torch.zeros(len(ground_truth), dtype=torch.bool, device=device)
    best_gt_iou = torch.zeros(len(ground_truth), dtype=torch.float32, device=device)
    if len(predictions) == 0 or len(ground_truth) == 0:
        return pred_match, gt_match, best_gt_iou
    overlaps = box_iou(predictions[:, :4], ground_truth)
    best_gt_iou = overlaps.max(dim=0).values
    for prediction_index in range(len(predictions)):
        values = overlaps[prediction_index].clone()
        values[gt_match] = -1.0
        value, ground_truth_index = values.max(dim=0)
        if float(value) >= iou_threshold:
            pred_match[prediction_index] = True
            gt_match[ground_truth_index] = True
    return pred_match, gt_match, best_gt_iou


def _average_precision(scores: list[float], matches: list[bool], ground_truth_count: int) -> float:
    if ground_truth_count <= 0 or not scores:
        return 0.0
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    true_positive = torch.tensor([matches[index] for index in order], dtype=torch.float64)
    false_positive = 1.0 - true_positive
    cumulative_tp = true_positive.cumsum(0)
    cumulative_fp = false_positive.cumsum(0)
    recall = cumulative_tp / float(ground_truth_count)
    precision = cumulative_tp / (cumulative_tp + cumulative_fp).clamp_min(1.0)
    recall = torch.cat((torch.zeros(1, dtype=recall.dtype), recall, torch.ones(1, dtype=recall.dtype)))
    precision = torch.cat((torch.zeros(1, dtype=precision.dtype), precision, torch.zeros(1, dtype=precision.dtype)))
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = torch.maximum(precision[index], precision[index + 1])
    changes = torch.nonzero(recall[1:] != recall[:-1], as_tuple=False).flatten()
    return float(((recall[changes + 1] - recall[changes]) * precision[changes + 1]).sum())


@torch.no_grad()
def evaluate_sign_scout(
    model: torch.nn.Module,
    loader: Iterable[dict[str, Any]],
    *,
    device: torch.device,
    input_size: int,
    output_stride: int = 4,
    maximum_predictions: int = 20,
    score_threshold: float = 0.01,
    iou_threshold: float = 0.5,
) -> SignScoutEvaluation:
    model.eval()
    image_count = 0
    ground_truth_count = 0
    prediction_count = 0
    target_collisions = 0
    weighted_loss = 0.0
    total_tp = 0
    recall_matches = {1: 0, 3: 0, 5: 0, 10: 0, maximum_predictions: 0}
    best_iou_sum = 0.0
    size_total = {"tiny": 0, "small": 0, "regular": 0}
    size_match = {"tiny": 0, "small": 0, "regular": 0}
    global_scores: list[float] = []
    global_matches: list[bool] = []
    started = perf_counter()

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        raw = model(images)
        losses = sign_scout_loss(raw, batch)
        decoded = decode_sign_scout(
            raw,
            input_size=input_size,
            output_stride=output_stride,
            topk=maximum_predictions,
            score_threshold=score_threshold,
        )
        batch_size = int(images.shape[0])
        image_count += batch_size
        weighted_loss += float(losses["total"]) * batch_size
        target_collisions += int(batch["collision_count"].sum())

        for batch_index, predictions in enumerate(decoded):
            count = int(batch["box_count"][batch_index])
            ground_truth = batch["input_boxes"][batch_index, :count].to(device)
            source_boxes = batch["source_boxes"][batch_index, :count]
            ground_truth_count += count
            prediction_count += len(predictions)
            pred_match, gt_match, best_iou = greedy_match(
                predictions,
                ground_truth,
                iou_threshold=iou_threshold,
            )
            total_tp += int(pred_match.sum())
            best_iou_sum += float(best_iou.sum())
            global_scores.extend(float(value) for value in predictions[:, 4].detach().cpu())
            global_matches.extend(bool(value) for value in pred_match.detach().cpu())

            for limit in recall_matches:
                _, limited_gt_match, _ = greedy_match(
                    predictions[:limit],
                    ground_truth,
                    iou_threshold=iou_threshold,
                )
                recall_matches[limit] += int(limited_gt_match.sum())

            minimum_side = torch.minimum(
                source_boxes[:, 2] - source_boxes[:, 0],
                source_boxes[:, 3] - source_boxes[:, 1],
            )
            for object_index, side in enumerate(minimum_side):
                value = float(side)
                name = "tiny" if value < 24.0 else "small" if value < 48.0 else "regular"
                size_total[name] += 1
                size_match[name] += int(gt_match[object_index])

    elapsed = perf_counter() - started
    precision = total_tp / float(max(prediction_count, 1))
    recall = total_tp / float(max(ground_truth_count, 1))
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / float(max(denominator, 1))

    return SignScoutEvaluation(
        images=image_count,
        ground_truth_objects=ground_truth_count,
        predictions=prediction_count,
        loss=weighted_loss / float(max(image_count, 1)),
        ap50=_average_precision(global_scores, global_matches, ground_truth_count),
        precision_at_20=precision,
        recall_at_20=recall,
        f1_at_20=f1,
        recall_at_1=ratio(recall_matches.get(1, 0), ground_truth_count),
        recall_at_3=ratio(recall_matches.get(3, 0), ground_truth_count),
        recall_at_5=ratio(recall_matches.get(5, 0), ground_truth_count),
        recall_at_10=ratio(recall_matches.get(10, 0), ground_truth_count),
        mean_best_iou=best_iou_sum / float(max(ground_truth_count, 1)),
        tiny_recall_lt24=ratio(size_match["tiny"], size_total["tiny"]),
        small_recall_24_48=ratio(size_match["small"], size_total["small"]),
        regular_recall_ge48=ratio(size_match["regular"], size_total["regular"]),
        target_collisions=target_collisions,
        wall_seconds=elapsed,
    )


@torch.no_grad()
def evaluate_sign_scout_tiled_sources(
    model: torch.nn.Module,
    dataset: TT100KSignLocatorDataset,
    *,
    device: torch.device,
    input_size: int = 512,
    tile_fraction: float = 0.60,
    maximum_predictions: int = 20,
    score_threshold: float = 0.01,
    iou_threshold: float = 0.5,
    max_sources: int | None = None,
) -> SignScoutEvaluation:
    """Evaluate four-view inference after merging boxes per original image."""

    model.eval()
    indices = dataset.indices
    if max_sources is not None:
        if max_sources <= 0:
            raise ValueError("max_sources must be positive")
        indices = indices[:max_sources]
    ground_truth_count = 0
    prediction_count = 0
    total_tp = 0
    recall_matches = {1: 0, 3: 0, 5: 0, 10: 0, maximum_predictions: 0}
    best_iou_sum = 0.0
    size_total = {"tiny": 0, "small": 0, "regular": 0}
    size_match = {"tiny": 0, "small": 0, "regular": 0}
    global_scores: list[float] = []
    global_matches: list[bool] = []
    started = perf_counter()

    for image_index in indices:
        record = dataset.images[image_index]
        with Image.open(record.path) as opened:
            source = opened.convert("RGB")
            predictions = detect_source_quadrants(
                model,
                source,
                device=device,
                input_size=input_size,
                tile_fraction=tile_fraction,
                topk_per_view=maximum_predictions,
                maximum_detections=maximum_predictions,
                score_threshold=score_threshold,
            )
        ground_truth = torch.tensor(
            [(obj.x1, obj.y1, obj.x2, obj.y2) for obj in record.objects],
            dtype=torch.float32,
            device=device,
        ).reshape(-1, 4)
        ground_truth_count += len(ground_truth)
        prediction_count += len(predictions)
        pred_match, gt_match, best_iou = greedy_match(
            predictions,
            ground_truth,
            iou_threshold=iou_threshold,
        )
        total_tp += int(pred_match.sum())
        best_iou_sum += float(best_iou.sum())
        global_scores.extend(predictions[:, 4].detach().cpu().tolist())
        global_matches.extend(pred_match.detach().cpu().tolist())
        for limit in recall_matches:
            _, limited_gt_match, _ = greedy_match(
                predictions[:limit],
                ground_truth,
                iou_threshold=iou_threshold,
            )
            recall_matches[limit] += int(limited_gt_match.sum())
        minimum_side = torch.minimum(
            ground_truth[:, 2] - ground_truth[:, 0],
            ground_truth[:, 3] - ground_truth[:, 1],
        )
        for object_index, side in enumerate(minimum_side):
            value = float(side)
            name = "tiny" if value < 24.0 else "small" if value < 48.0 else "regular"
            size_total[name] += 1
            size_match[name] += int(gt_match[object_index])

    precision = total_tp / float(max(prediction_count, 1))
    recall = total_tp / float(max(ground_truth_count, 1))
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / float(max(denominator, 1))

    return SignScoutEvaluation(
        images=len(indices),
        ground_truth_objects=ground_truth_count,
        predictions=prediction_count,
        loss=float("nan"),
        ap50=_average_precision(global_scores, global_matches, ground_truth_count),
        precision_at_20=precision,
        recall_at_20=recall,
        f1_at_20=f1,
        recall_at_1=ratio(recall_matches.get(1, 0), ground_truth_count),
        recall_at_3=ratio(recall_matches.get(3, 0), ground_truth_count),
        recall_at_5=ratio(recall_matches.get(5, 0), ground_truth_count),
        recall_at_10=ratio(recall_matches.get(10, 0), ground_truth_count),
        mean_best_iou=best_iou_sum / float(max(ground_truth_count, 1)),
        tiny_recall_lt24=ratio(size_match["tiny"], size_total["tiny"]),
        small_recall_24_48=ratio(size_match["small"], size_total["small"]),
        regular_recall_ge48=ratio(size_match["regular"], size_total["regular"]),
        target_collisions=0,
        wall_seconds=perf_counter() - started,
    )
