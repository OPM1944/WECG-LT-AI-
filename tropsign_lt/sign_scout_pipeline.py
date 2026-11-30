"""Electrical reference orchestration for SignScout -> Tail classification.

This module fixes the end-to-end data contract.  The detector consumes a
letterboxed full scene, decoded boxes are projected back to source coordinates,
and the classifier consumes 64x64 letterboxes cropped from original pixels.
LTsim runners can later replace either model call without changing geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PIL import Image
import torch
from torch import Tensor

from .sign_scout import decode_sign_scout, merge_sign_scout_detections
from .tt100k_sign_locator import (
    _pil_to_tensor,
    crop_original_resolution_rois,
    letterbox_source_image,
    letterbox_source_window,
    project_input_boxes_to_source,
    quadrant_source_windows,
)


@dataclass(frozen=True)
class SignScoutTailResult:
    detector_input: Tensor
    detector_raw: Tensor
    input_boxes: Tensor
    source_boxes: Tensor
    detection_scores: Tensor
    roi_batch: Tensor
    class_logits: Tensor
    class_ids: Tensor

    @property
    def detections(self) -> int:
        return int(self.source_boxes.shape[0])


@torch.no_grad()
def detect_source_quadrants(
    detector: torch.nn.Module,
    source_image: Image.Image,
    *,
    device: torch.device,
    input_size: int = 512,
    tile_fraction: float = 0.60,
    topk_per_view: int = 10,
    maximum_detections: int = 20,
    score_threshold: float = 0.05,
    nms_iou: float = 0.30,
) -> Tensor:
    """Run four overlapping high-detail views and merge in source coordinates."""

    source_image = source_image.convert("RGB")
    windows = quadrant_source_windows(*source_image.size, tile_fraction=tile_fraction)
    views: list[Tensor] = []
    transforms = []
    for window in windows:
        image, transform = letterbox_source_window(source_image, window, input_size)
        views.append(_pil_to_tensor(image))
        transforms.append(transform)
    raw = detector(torch.stack(views, dim=0).to(device))
    decoded = decode_sign_scout(
        raw,
        input_size=input_size,
        output_stride=4,
        topk=topk_per_view,
        score_threshold=score_threshold,
        nms_iou=nms_iou,
    )
    source_detections = []
    for detections, transform in zip(decoded, transforms):
        if detections.numel() == 0:
            continue
        boxes = project_input_boxes_to_source(detections[:, :4], transform)
        source_detections.append(torch.cat((boxes, detections[:, 4:5]), dim=1))
    if not source_detections:
        return raw.new_zeros((0, 5))
    return merge_sign_scout_detections(
        torch.cat(source_detections, dim=0),
        nms_iou=nms_iou,
        maximum_detections=maximum_detections,
    )


@torch.no_grad()
def run_sign_scout_tail_reference(
    detector: torch.nn.Module,
    classifier: torch.nn.Module,
    source_image: Image.Image,
    *,
    device: torch.device,
    input_size: int | None = None,
    classifier_size: int = 64,
    topk: int = 5,
    score_threshold: float = 0.10,
    roi_margin_ratio: float = 0.20,
) -> SignScoutTailResult:
    """Run the deterministic PyTorch reference of the complete visual path."""

    if input_size is None:
        spec: Any = getattr(detector, "spec", None)
        input_size = int(getattr(spec, "input_size", 512))
    detector_image, transform = letterbox_source_image(source_image, input_size)
    detector_input = _pil_to_tensor(detector_image).unsqueeze(0).to(device)
    detector_raw = detector(detector_input)
    decoded = decode_sign_scout(
        detector_raw,
        input_size=input_size,
        output_stride=4,
        topk=topk,
        score_threshold=score_threshold,
    )[0]
    input_boxes = decoded[:, :4]
    scores = decoded[:, 4]
    source_boxes = project_input_boxes_to_source(input_boxes, transform)
    crops = crop_original_resolution_rois(
        source_image,
        source_boxes,
        classifier_size=classifier_size,
        margin_ratio=roi_margin_ratio,
    )
    if crops:
        roi_batch = torch.stack([_pil_to_tensor(crop) for crop in crops], dim=0).to(device)
        class_logits = classifier(roi_batch)
        class_ids = class_logits.argmax(dim=1)
    else:
        roi_batch = detector_input.new_zeros((0, 3, classifier_size, classifier_size))
        num_classes = int(getattr(classifier, "num_classes", 0))
        if num_classes <= 0:
            head = getattr(classifier, "head", None)
            num_classes = int(getattr(head, "out_features", 0))
        class_logits = detector_input.new_zeros((0, num_classes))
        class_ids = torch.empty(0, dtype=torch.long, device=device)
    return SignScoutTailResult(
        detector_input=detector_input,
        detector_raw=detector_raw,
        input_boxes=input_boxes,
        source_boxes=source_boxes,
        detection_scores=scores,
        roi_batch=roi_batch,
        class_logits=class_logits,
        class_ids=class_ids,
    )
