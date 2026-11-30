"""Tiny LTsim-mappable class-agnostic traffic-sign localiser.

``SignScoutLT`` keeps all learned Conv operations on the LTsim MVM path.  Two
space-to-depth permutations preserve the 512-pixel input samples while moving
the learned work to a stride-4 grid.  Parameter-free channel shifts enlarge
the receptive field; 1x1 optical projections mix the shifted channels.

The five output channels are: centre heatmap logit, x/y sub-cell offsets and
log width/height.  Decoding, local maximum suppression, box arithmetic and
cropping are scalar/index operations rather than electronic matrix products.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any, Sequence

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ltsim_layers import LTSimMVMRunner
from .model import fold_conv_bn


@dataclass(frozen=True)
class SignScoutSpec:
    in_channels: int = 3
    input_size: int = 512
    stem_channels: int = 8
    hidden_channels: int = 16
    shift_dilations: tuple[int, ...] = (1, 2, 4)
    output_channels: int = 5

    @property
    def output_stride(self) -> int:
        return 4

    @property
    def output_size(self) -> int:
        return self.input_size // self.output_stride


@dataclass(frozen=True)
class SignScoutPyramidSpec:
    """Higher-capacity stride-8 context trunk with a stride-4 subpixel head."""

    in_channels: int = 3
    input_size: int = 512
    stem_channels: int = 8
    shallow_channels: int = 16
    context_channels: int = 24
    hidden_channels: int = 32
    shift_dilations: tuple[int, ...] = (1, 2)
    output_channels: int = 5

    @property
    def output_stride(self) -> int:
        return 4

    @property
    def output_size(self) -> int:
        return self.input_size // self.output_stride


@dataclass(frozen=True)
class SignScoutMVMShape:
    batch: int
    tokens: int
    augmented_input_dim: int
    output_dim: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.batch, self.tokens, self.augmented_input_dim, self.output_dim)


@dataclass(frozen=True)
class SignScoutResourceReport:
    trainable_parameters: int
    state_tensor_bytes: int
    serialized_weights_bytes: int
    trainable_optical_macs: int
    learned_mvm_count: int
    output_stride: int
    output_grid: tuple[int, int]
    mvm_shapes: tuple[SignScoutMVMShape, ...]
    optical_linear_ratio: float = 1.0
    electronic_matrix_macs: int = 0

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["mvm_shapes"] = [shape.as_tuple() for shape in self.mvm_shapes]
        return result


def _shift_one(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    height, width = x.shape[-2:]
    padding_y = abs(int(dy))
    padding_x = abs(int(dx))
    padded = F.pad(x, (padding_x, padding_x, padding_y, padding_y))
    y0 = padding_y - int(dy)
    x0 = padding_x - int(dx)
    return padded[..., y0 : y0 + height, x0 : x0 + width]


def channel_shift(x: torch.Tensor, dilation: int) -> torch.Tensor:
    """Shift channel groups in eight directions plus one stationary group."""

    if x.ndim != 4:
        raise ValueError("channel_shift expects BCHW input")
    if dilation <= 0:
        raise ValueError("shift dilation must be positive")
    channels = int(x.shape[1])
    directions = (
        (0, 0),
        (-dilation, 0),
        (dilation, 0),
        (0, -dilation),
        (0, dilation),
        (-dilation, -dilation),
        (-dilation, dilation),
        (dilation, -dilation),
        (dilation, dilation),
    )
    if channels < len(directions):
        raise ValueError("channel_shift needs at least nine channels")
    base, remainder = divmod(channels, len(directions))
    sizes = [base + (index < remainder) for index in range(len(directions))]
    groups = torch.split(x, sizes, dim=1)
    return torch.cat(
        [_shift_one(group, dy, dx) for group, (dy, dx) in zip(groups, directions)],
        dim=1,
    )


class SignScoutLT(nn.Module):
    """Stride-4 one-class localiser with only dense LTsim-friendly 1x1 MVMs."""

    def __init__(self, spec: SignScoutSpec | None = None) -> None:
        super().__init__()
        self.spec = spec or SignScoutSpec()
        if self.spec.input_size <= 0 or self.spec.input_size % 4:
            raise ValueError("input_size must be positive and divisible by four")
        if self.spec.in_channels != 3:
            raise ValueError("the audited SignScout contract expects RGB input")
        if self.spec.hidden_channels < 9:
            raise ValueError("hidden_channels must be at least nine for directional shifts")
        if self.spec.output_channels != 5:
            raise ValueError("SignScout output contract requires exactly five channels")

        self.conv1 = nn.Conv2d(4 * self.spec.in_channels, self.spec.stem_channels, 1, bias=True)
        self.bn1 = nn.BatchNorm2d(self.spec.stem_channels)
        self.conv2 = nn.Conv2d(4 * self.spec.stem_channels, self.spec.hidden_channels, 1, bias=True)
        self.bn2 = nn.BatchNorm2d(self.spec.hidden_channels)
        for index, _ in enumerate(self.spec.shift_dilations, start=1):
            setattr(
                self,
                f"mix{index}",
                nn.Conv2d(self.spec.hidden_channels, self.spec.hidden_channels, 1, bias=True),
            )
            setattr(self, f"mix_bn{index}", nn.BatchNorm2d(self.spec.hidden_channels))
        self.head = nn.Conv2d(self.spec.hidden_channels, self.spec.output_channels, 1, bias=True)
        self.relu = nn.ReLU()
        self.reset_detection_head()

    def reset_detection_head(self, prior_probability: float = 0.01) -> None:
        if not 0.0 < prior_probability < 1.0:
            raise ValueError("prior probability must lie in (0, 1)")
        nn.init.normal_(self.head.weight, std=0.001)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = -math.log((1.0 - prior_probability) / prior_probability)

    @staticmethod
    def _space_to_depth(x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("space-to-depth requires even spatial dimensions")
        return F.pixel_unshuffle(x, 2)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(self._space_to_depth(x))))
        x = self.relu(self.bn2(self.conv2(self._space_to_depth(x))))
        for index, dilation in enumerate(self.spec.shift_dilations, start=1):
            residual = x
            x = channel_shift(x, dilation)
            x = getattr(self, f"mix_bn{index}")(getattr(self, f"mix{index}")(x))
            x = self.relu(x + residual)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    @staticmethod
    def split_outputs(raw: torch.Tensor) -> dict[str, torch.Tensor]:
        if raw.ndim != 4 or raw.shape[1] != 5:
            raise ValueError("SignScout raw output must have shape [B,5,H,W]")
        return {
            "heatmap": raw[:, 0:1],
            "offset": raw[:, 1:3],
            "log_size": raw[:, 3:5],
        }

    @staticmethod
    def _optical_folded_conv(
        x: torch.Tensor,
        conv: nn.Conv2d,
        bn: nn.BatchNorm2d,
        runner: LTSimMVMRunner,
    ) -> torch.Tensor:
        weight, bias = fold_conv_bn(conv, bn)
        return runner.conv2d_params(
            x,
            weight,
            bias,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
        )

    @torch.no_grad()
    def forward_ltsim(self, x: torch.Tensor, runner: LTSimMVMRunner) -> torch.Tensor:
        x = self._space_to_depth(x)
        x = self.relu(self._optical_folded_conv(x, self.conv1, self.bn1, runner))
        x = self._space_to_depth(x)
        x = self.relu(self._optical_folded_conv(x, self.conv2, self.bn2, runner))
        for index, dilation in enumerate(self.spec.shift_dilations, start=1):
            residual = x
            x = channel_shift(x, dilation)
            x = self._optical_folded_conv(
                x,
                getattr(self, f"mix{index}"),
                getattr(self, f"mix_bn{index}"),
                runner,
            )
            x = self.relu(x + residual)
        return runner.conv2d_params(
            x,
            self.head.weight.detach(),
            self.head.bias.detach(),
            stride=1,
            padding=0,
            dilation=1,
        )

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "name": "SignScout-LT",
            "spec": asdict(self.spec),
            "output_stride": self.spec.output_stride,
            "output_semantics": ["center_heatmap", "offset_x", "offset_y", "log_width", "log_height"],
            "learned_linear_ops": "all Conv operations routed through LTsim MVM",
            "electronic_ops": [
                "pixel_unshuffle (bijective permutation)",
                "channel shift (index permutation)",
                "residual scalar addition",
                "relu",
                "sigmoid/local-max/top-k",
                "box decode and original-coordinate crop",
            ],
        }


class SignScoutPyramidLT(nn.Module):
    """12k-parameter context model with one dense spatial optical convolution."""

    def __init__(self, spec: SignScoutPyramidSpec | None = None) -> None:
        super().__init__()
        self.spec = spec or SignScoutPyramidSpec()
        if self.spec.input_size <= 0 or self.spec.input_size % 8:
            raise ValueError("pyramid input_size must be positive and divisible by eight")
        if self.spec.in_channels != 3 or self.spec.output_channels != 5:
            raise ValueError("pyramid SignScout expects RGB input and five outputs")
        if self.spec.hidden_channels < 9:
            raise ValueError("hidden_channels must be at least nine")
        self.conv1 = nn.Conv2d(4 * self.spec.in_channels, self.spec.stem_channels, 1, bias=True)
        self.bn1 = nn.BatchNorm2d(self.spec.stem_channels)
        self.conv2 = nn.Conv2d(4 * self.spec.stem_channels, self.spec.shallow_channels, 1, bias=True)
        self.bn2 = nn.BatchNorm2d(self.spec.shallow_channels)
        self.conv3 = nn.Conv2d(4 * self.spec.shallow_channels, self.spec.context_channels, 1, bias=True)
        self.bn3 = nn.BatchNorm2d(self.spec.context_channels)
        self.spatial = nn.Conv2d(
            self.spec.context_channels,
            self.spec.hidden_channels,
            3,
            padding=1,
            bias=True,
        )
        self.spatial_bn = nn.BatchNorm2d(self.spec.hidden_channels)
        for index, _ in enumerate(self.spec.shift_dilations, start=1):
            setattr(
                self,
                f"mix{index}",
                nn.Conv2d(self.spec.hidden_channels, self.spec.hidden_channels, 1, bias=True),
            )
            setattr(self, f"mix_bn{index}", nn.BatchNorm2d(self.spec.hidden_channels))
        self.shallow_head = nn.Conv2d(self.spec.shallow_channels, self.spec.output_channels, 1, bias=True)
        self.deep_head = nn.Conv2d(
            self.spec.hidden_channels,
            4 * self.spec.output_channels,
            1,
            bias=True,
        )
        self.relu = nn.ReLU()
        self.reset_detection_heads()

    @staticmethod
    def _space_to_depth(x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("space-to-depth requires even spatial dimensions")
        return F.pixel_unshuffle(x, 2)

    def reset_detection_heads(self, prior_probability: float = 0.01) -> None:
        if not 0.0 < prior_probability < 1.0:
            raise ValueError("prior probability must lie in (0, 1)")
        nn.init.normal_(self.shallow_head.weight, std=0.001)
        nn.init.zeros_(self.shallow_head.bias)
        nn.init.normal_(self.deep_head.weight, std=0.001)
        nn.init.zeros_(self.deep_head.bias)
        with torch.no_grad():
            self.shallow_head.bias[0] = -math.log((1.0 - prior_probability) / prior_probability)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.relu(self.bn1(self.conv1(self._space_to_depth(x))))
        shallow = self.relu(self.bn2(self.conv2(self._space_to_depth(x))))
        x = self.relu(self.bn3(self.conv3(self._space_to_depth(shallow))))
        x = self.relu(self.spatial_bn(self.spatial(x)))
        for index, dilation in enumerate(self.spec.shift_dilations, start=1):
            residual = x
            x = channel_shift(x, dilation)
            x = getattr(self, f"mix_bn{index}")(getattr(self, f"mix{index}")(x))
            x = self.relu(x + residual)
        return shallow, x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow, deep = self.forward_features(x)
        return self.shallow_head(shallow) + F.pixel_shuffle(self.deep_head(deep), 2)

    @staticmethod
    def _optical_folded_conv(
        x: torch.Tensor,
        conv: nn.Conv2d,
        bn: nn.BatchNorm2d,
        runner: LTSimMVMRunner,
    ) -> torch.Tensor:
        weight, bias = fold_conv_bn(conv, bn)
        return runner.conv2d_params(
            x,
            weight,
            bias,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
        )

    @torch.no_grad()
    def forward_ltsim(self, x: torch.Tensor, runner: LTSimMVMRunner) -> torch.Tensor:
        x = self.relu(self._optical_folded_conv(self._space_to_depth(x), self.conv1, self.bn1, runner))
        shallow = self.relu(
            self._optical_folded_conv(self._space_to_depth(x), self.conv2, self.bn2, runner)
        )
        shallow_raw = runner.conv2d_params(
            shallow,
            self.shallow_head.weight.detach(),
            self.shallow_head.bias.detach(),
            stride=1,
            padding=0,
            dilation=1,
        )
        x = self.relu(
            self._optical_folded_conv(self._space_to_depth(shallow), self.conv3, self.bn3, runner)
        )
        x = self.relu(self._optical_folded_conv(x, self.spatial, self.spatial_bn, runner))
        for index, dilation in enumerate(self.spec.shift_dilations, start=1):
            residual = x
            x = channel_shift(x, dilation)
            x = self._optical_folded_conv(
                x,
                getattr(self, f"mix{index}"),
                getattr(self, f"mix_bn{index}"),
                runner,
            )
            x = self.relu(x + residual)
        deep_raw = runner.conv2d_params(
            x,
            self.deep_head.weight.detach(),
            self.deep_head.bias.detach(),
            stride=1,
            padding=0,
            dilation=1,
        )
        return shallow_raw + F.pixel_shuffle(deep_raw, 2)

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "name": "SignScout-Pyramid-LT",
            "spec": asdict(self.spec),
            "output_stride": self.spec.output_stride,
            "output_semantics": ["center_heatmap", "offset_x", "offset_y", "log_width", "log_height"],
            "learned_linear_ops": "all Conv operations routed through LTsim MVM",
            "electronic_ops": [
                "pixel_unshuffle/pixel_shuffle (bijective permutations)",
                "channel shift (index permutation)",
                "residual and cross-scale scalar addition",
                "relu",
                "sigmoid/local-max/top-k",
                "box decode and original-coordinate crop",
            ],
        }

def sign_scout_loss(
    raw: torch.Tensor,
    target: dict[str, torch.Tensor],
    *,
    offset_weight: float = 1.0,
    size_weight: float = 0.10,
    iou_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Modified focal centre loss plus masked offset/size regression."""

    # Keep the loss itself in FP32 even when the forward pass is under AMP.
    # In FP16, ``1.0 - 1e-4`` rounds back to 1.0.  A saturated sigmoid can
    # then reach the endpoint and make the focal logarithm non-finite.  The
    # cast remains differentiable and leaves the deployed model unchanged.
    prediction = {
        name: value.float()
        for name, value in SignScoutLT.split_outputs(raw).items()
    }
    heatmap_target = target["heatmap"].to(device=raw.device, dtype=torch.float32)
    mask = target["regression_mask"].to(device=raw.device, dtype=torch.float32)
    offset_target = target["offset"].to(device=raw.device, dtype=torch.float32)
    size_target = target["log_size"].to(device=raw.device, dtype=torch.float32)

    probability = prediction["heatmap"].sigmoid().clamp(1e-4, 1.0 - 1e-4)
    positives = heatmap_target.eq(1.0)
    negatives = heatmap_target.lt(1.0)
    negative_weight = (1.0 - heatmap_target).pow(4.0)
    positive_loss = -(probability.log()) * (1.0 - probability).pow(2.0) * positives
    negative_loss = -((1.0 - probability).log()) * probability.pow(2.0) * negative_weight * negatives
    positive_count = positives.sum().clamp_min(1).to(torch.float32)
    heatmap_loss = (positive_loss.sum() + negative_loss.sum()) / positive_count

    expanded_mask = mask.expand_as(offset_target)
    regression_count = expanded_mask.sum().clamp_min(1.0)
    offset_loss = F.smooth_l1_loss(
        prediction["offset"].sigmoid() * expanded_mask,
        offset_target * expanded_mask,
        reduction="sum",
    ) / regression_count
    size_loss = F.smooth_l1_loss(
        prediction["log_size"] * expanded_mask,
        size_target * expanded_mask,
        reduction="sum",
    ) / regression_count

    # Directly align the positive-cell geometry with the IoU>=0.5 proposal
    # contract.  Centres are expressed within their common output-grid cell,
    # so absolute grid coordinates cancel.  Generalized IoU preserves a
    # useful gradient even when a badly regressed box does not overlap yet.
    valid = mask[:, 0].bool()
    if bool(valid.any()):
        predicted_center = prediction["offset"].sigmoid().permute(0, 2, 3, 1)[valid]
        target_center = offset_target.permute(0, 2, 3, 1)[valid]
        minimum_log = math.log(0.125)
        maximum_log = math.log(float(max(raw.shape[-2:])))
        predicted_size = (
            prediction["log_size"]
            .permute(0, 2, 3, 1)[valid]
            .clamp(minimum_log, maximum_log)
            .exp()
        )
        target_size = size_target.permute(0, 2, 3, 1)[valid].exp()
        predicted_min = predicted_center - 0.5 * predicted_size
        predicted_max = predicted_center + 0.5 * predicted_size
        target_min = target_center - 0.5 * target_size
        target_max = target_center + 0.5 * target_size
        intersection = (
            torch.minimum(predicted_max, target_max)
            - torch.maximum(predicted_min, target_min)
        ).clamp_min(0.0).prod(dim=1)
        predicted_area = predicted_size.prod(dim=1)
        target_area = target_size.prod(dim=1)
        union = predicted_area + target_area - intersection
        iou = intersection / union.clamp_min(1e-8)
        enclosing_area = (
            torch.maximum(predicted_max, target_max)
            - torch.minimum(predicted_min, target_min)
        ).clamp_min(0.0).prod(dim=1)
        generalized_iou = iou - (enclosing_area - union) / enclosing_area.clamp_min(1e-8)
        iou_loss = (1.0 - generalized_iou).mean()
    else:
        iou_loss = prediction["log_size"].sum() * 0.0
    total = (
        heatmap_loss
        + float(offset_weight) * offset_loss
        + float(size_weight) * size_loss
        + float(iou_weight) * iou_loss
    )
    return {
        "total": total,
        "heatmap": heatmap_loss,
        "offset": offset_loss,
        "size": size_loss,
        "iou": iou_loss,
        "positive_centers": positives.sum().to(raw.dtype),
    }


def box_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    if boxes_a.ndim != 2 or boxes_b.ndim != 2 or boxes_a.shape[1:] != (4,) or boxes_b.shape[1:] != (4,):
        raise ValueError("box_iou expects [N,4] and [M,4]")
    top_left = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = (bottom_right - top_left).clamp_min(0.0).prod(dim=-1)
    area_a = (boxes_a[:, 2:] - boxes_a[:, :2]).clamp_min(0.0).prod(dim=-1)
    area_b = (boxes_b[:, 2:] - boxes_b[:, :2]).clamp_min(0.0).prod(dim=-1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / union.clamp_min(1e-8)


def _greedy_nms(boxes: torch.Tensor, scores: torch.Tensor, threshold: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: list[torch.Tensor] = []
    while order.numel() > 0:
        current = order[0]
        keep.append(current)
        if order.numel() == 1:
            break
        remaining = order[1:]
        overlaps = box_iou(boxes[current : current + 1], boxes[remaining]).squeeze(0)
        order = remaining[overlaps <= threshold]
    return torch.stack(keep)


def merge_sign_scout_detections(
    detections: torch.Tensor,
    *,
    nms_iou: float = 0.30,
    maximum_detections: int | None = None,
) -> torch.Tensor:
    """Merge possibly overlapping ``[x1,y1,x2,y2,score]`` detections."""

    if detections.ndim != 2 or detections.shape[1] != 5:
        raise ValueError("detections must have shape [N,5]")
    if detections.numel() == 0:
        return detections
    order = detections[:, 4].argsort(descending=True)
    detections = detections[order]
    keep = _greedy_nms(detections[:, :4], detections[:, 4], nms_iou)
    if maximum_detections is not None:
        if maximum_detections <= 0:
            raise ValueError("maximum_detections must be positive")
        keep = keep[:maximum_detections]
    return detections[keep]


@torch.no_grad()
def decode_sign_scout(
    raw: torch.Tensor,
    *,
    input_size: int,
    output_stride: int = 4,
    topk: int = 20,
    score_threshold: float = 0.05,
    nms_iou: float = 0.30,
) -> list[torch.Tensor]:
    """Decode a batch into ``[x1,y1,x2,y2,score]`` input-space boxes."""

    if topk <= 0 or not 0.0 <= score_threshold <= 1.0 or not 0.0 <= nms_iou <= 1.0:
        raise ValueError("invalid decoder configuration")
    output = SignScoutLT.split_outputs(raw)
    heatmap = output["heatmap"].sigmoid()
    local_max = F.max_pool2d(heatmap, kernel_size=3, stride=1, padding=1)
    heatmap = heatmap * heatmap.eq(local_max)
    batch, _, height, width = heatmap.shape
    count = min(int(topk), height * width)
    scores, indices = heatmap.reshape(batch, -1).topk(count, dim=1)
    offset = output["offset"].sigmoid().reshape(batch, 2, -1)
    log_size = output["log_size"].reshape(batch, 2, -1)
    results: list[torch.Tensor] = []
    minimum_log = math.log(0.125)
    maximum_log = math.log(input_size / float(output_stride))
    for batch_index in range(batch):
        selected = indices[batch_index]
        selected_scores = scores[batch_index]
        valid = selected_scores >= score_threshold
        selected = selected[valid]
        selected_scores = selected_scores[valid]
        if selected.numel() == 0:
            results.append(raw.new_zeros((0, 5)))
            continue
        ys = torch.div(selected, width, rounding_mode="floor")
        xs = selected.remainder(width)
        gathered_offset = offset[batch_index, :, selected]
        gathered_size = log_size[batch_index, :, selected].clamp(minimum_log, maximum_log).exp()
        center_x = (xs.to(raw.dtype) + gathered_offset[0]) * output_stride
        center_y = (ys.to(raw.dtype) + gathered_offset[1]) * output_stride
        box_width = gathered_size[0] * output_stride
        box_height = gathered_size[1] * output_stride
        boxes = torch.stack(
            (
                center_x - 0.5 * box_width,
                center_y - 0.5 * box_height,
                center_x + 0.5 * box_width,
                center_y + 0.5 * box_height,
            ),
            dim=1,
        ).clamp(0.0, float(input_size))
        keep = _greedy_nms(boxes, selected_scores, nms_iou)
        results.append(torch.cat((boxes[keep], selected_scores[keep, None]), dim=1))
    return results


def compute_sign_scout_resources(spec: SignScoutSpec | None = None) -> SignScoutResourceReport:
    spec = spec or SignScoutSpec()
    model = SignScoutLT(spec)
    stage1_size = spec.input_size // 2
    stage2_size = spec.input_size // 4
    layer_shapes = [
        SignScoutMVMShape(1, stage1_size * stage1_size, 4 * spec.in_channels + 1, spec.stem_channels),
        SignScoutMVMShape(1, stage2_size * stage2_size, 4 * spec.stem_channels + 1, spec.hidden_channels),
        *(
            SignScoutMVMShape(1, stage2_size * stage2_size, spec.hidden_channels + 1, spec.hidden_channels)
            for _ in spec.shift_dilations
        ),
        SignScoutMVMShape(1, stage2_size * stage2_size, spec.hidden_channels + 1, spec.output_channels),
    ]
    macs = (
        stage1_size * stage1_size * (4 * spec.in_channels) * spec.stem_channels
        + stage2_size * stage2_size * (4 * spec.stem_channels) * spec.hidden_channels
        + len(spec.shift_dilations) * stage2_size * stage2_size * spec.hidden_channels * spec.hidden_channels
        + stage2_size * stage2_size * spec.hidden_channels * spec.output_channels
    )
    state_bytes = sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values())
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    return SignScoutResourceReport(
        trainable_parameters=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        state_tensor_bytes=int(state_bytes),
        serialized_weights_bytes=int(buffer.tell()),
        trainable_optical_macs=int(macs),
        learned_mvm_count=len(layer_shapes),
        output_stride=spec.output_stride,
        output_grid=(stage2_size, stage2_size),
        mvm_shapes=tuple(layer_shapes),
    )


def compute_sign_scout_pyramid_resources(
    spec: SignScoutPyramidSpec | None = None,
) -> SignScoutResourceReport:
    spec = spec or SignScoutPyramidSpec()
    model = SignScoutPyramidLT(spec)
    size2 = spec.input_size // 2
    size4 = spec.input_size // 4
    size8 = spec.input_size // 8
    shapes = [
        SignScoutMVMShape(1, size2 * size2, 4 * spec.in_channels + 1, spec.stem_channels),
        SignScoutMVMShape(1, size4 * size4, 4 * spec.stem_channels + 1, spec.shallow_channels),
        SignScoutMVMShape(1, size4 * size4, spec.shallow_channels + 1, spec.output_channels),
        SignScoutMVMShape(1, size8 * size8, 4 * spec.shallow_channels + 1, spec.context_channels),
        SignScoutMVMShape(1, size8 * size8, 9 * spec.context_channels + 1, spec.hidden_channels),
        *(
            SignScoutMVMShape(1, size8 * size8, spec.hidden_channels + 1, spec.hidden_channels)
            for _ in spec.shift_dilations
        ),
        SignScoutMVMShape(1, size8 * size8, spec.hidden_channels + 1, 4 * spec.output_channels),
    ]
    macs = (
        size2 * size2 * 4 * spec.in_channels * spec.stem_channels
        + size4 * size4 * 4 * spec.stem_channels * spec.shallow_channels
        + size4 * size4 * spec.shallow_channels * spec.output_channels
        + size8 * size8 * 4 * spec.shallow_channels * spec.context_channels
        + size8 * size8 * 9 * spec.context_channels * spec.hidden_channels
        + len(spec.shift_dilations) * size8 * size8 * spec.hidden_channels * spec.hidden_channels
        + size8 * size8 * spec.hidden_channels * 4 * spec.output_channels
    )
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    return SignScoutResourceReport(
        trainable_parameters=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        state_tensor_bytes=sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values()),
        serialized_weights_bytes=int(buffer.tell()),
        trainable_optical_macs=int(macs),
        learned_mvm_count=len(shapes),
        output_stride=spec.output_stride,
        output_grid=(size4, size4),
        mvm_shapes=tuple(shapes),
    )
