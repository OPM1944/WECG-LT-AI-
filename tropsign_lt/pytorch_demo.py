"""Pure-PyTorch prototype for the two-camera TropSign perception path.

The prototype deliberately keeps the simulator boundary out of the model.  It
accepts ordinary tensors and demonstrates the intended data path:

    wide camera sequence -> sign candidate + box
    tele camera ROI      -> sign class + pixel mask
    wide sequence + motion features -> risk class + TTC

The synthetic dataset in this file is a deterministic shape-level fixture for
pipeline and tensor-shape validation.  It is not benchmark evidence and does
not replace a real traffic-scene dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Dataset


SCENARIO_NAMES = (
    "normal",
    "pedestrian_crossing",
    "vehicle_brake",
    "road_block",
)

SIGN_NAMES = (
    "warning",
    "prohibition",
    "speed_limit",
    "school_zone",
)

RISK_NAMES = ("low", "caution", "danger")


@dataclass(frozen=True)
class SyntheticSequenceSpec:
    """Small image specification kept intentionally CPU-friendly."""

    window: int = 8
    height: int = 64
    width: int = 96
    roi_size: int = 32
    sign_classes: int = 4
    motion_features: int = 4


def _paint_mask(image: Tensor, mask: Tensor, color: Tensor) -> None:
    """Paint ``color`` into a CHW image at a boolean HW mask."""

    image[:, mask] = color.to(device=image.device, dtype=image.dtype).view(3, 1)


def _paint_rect(image: Tensor, x0: int, y0: int, x1: int, y1: int, color: Tensor) -> None:
    """Paint a clipped rectangle into a CHW image."""

    height, width = image.shape[-2:]
    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)
    if x0 < x1 and y0 < y1:
        image[:, y0:y1, x0:x1] = color.to(device=image.device, dtype=image.dtype).view(3, 1, 1)


def _paint_circle(image: Tensor, cx: int, cy: int, radius: int, color: Tensor) -> None:
    height, width = image.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=image.device),
        torch.arange(width, device=image.device),
        indexing="ij",
    )
    mask = (xx - cx).square() + (yy - cy).square() <= radius * radius
    _paint_mask(image, mask, color)


def _make_sign_patch(class_id: int, size: int, device: torch.device | None = None) -> Tuple[Tensor, Tensor]:
    """Return a small RGB sign patch and its binary foreground mask."""

    device = device or torch.device("cpu")
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, size, device=device),
        torch.linspace(-1.0, 1.0, size, device=device),
        indexing="ij",
    )
    rgb = torch.full((3, size, size), 0.08, device=device)
    foreground = torch.zeros((size, size), dtype=torch.bool, device=device)

    if class_id == 0:  # yellow warning diamond
        foreground = xx.abs() + yy.abs() <= 0.88
        rgb[:, foreground] = torch.tensor((0.95, 0.68, 0.08), device=device).view(3, 1)
        inner = xx.abs() + yy.abs() <= 0.62
        rgb[:, inner] = torch.tensor((0.12, 0.08, 0.03), device=device).view(3, 1)
        inner2 = xx.abs() + yy.abs() <= 0.48
        rgb[:, inner2] = torch.tensor((0.95, 0.68, 0.08), device=device).view(3, 1)
    elif class_id == 1:  # red prohibition circle
        outer = xx.square() + yy.square() <= 0.86**2
        inner = xx.square() + yy.square() <= 0.64**2
        foreground = outer
        rgb[:, outer] = torch.tensor((0.92, 0.08, 0.10), device=device).view(3, 1)
        rgb[:, inner] = torch.tensor((0.92, 0.92, 0.88), device=device).view(3, 1)
        bar = (yy - 0.18 * xx).abs() < 0.16
        rgb[:, bar & inner] = torch.tensor((0.92, 0.08, 0.10), device=device).view(3, 1)
    elif class_id == 2:  # speed-limit circle
        outer = xx.square() + yy.square() <= 0.86**2
        inner = xx.square() + yy.square() <= 0.68**2
        foreground = outer
        rgb[:, outer] = torch.tensor((0.92, 0.08, 0.10), device=device).view(3, 1)
        rgb[:, inner] = torch.tensor((0.96, 0.96, 0.92), device=device).view(3, 1)
        digit = ((xx.abs() < 0.10) & (yy.abs() < 0.42)) | ((yy.abs() < 0.10) & (xx.abs() < 0.42))
        rgb[:, digit & inner] = torch.tensor((0.05, 0.08, 0.12), device=device).view(3, 1)
    else:  # blue-centred school-zone diamond
        foreground = xx.abs() + yy.abs() <= 0.88
        rgb[:, foreground] = torch.tensor((0.95, 0.72, 0.10), device=device).view(3, 1)
        child = (xx / 0.30).square() + ((yy + 0.05) / 0.38).square() <= 1.0
        rgb[:, child & foreground] = torch.tensor((0.04, 0.28, 0.72), device=device).view(3, 1)

    return rgb.clamp(0.0, 1.0), foreground.float()


class SyntheticRoadSequenceDataset(Dataset):
    """Deterministic road sequences for exercising the complete model path.

    Each item contains eight wide-camera frames, one tele-camera crop made
    from the final wide frame, a sign box/mask target, and simple tracked
    motion features.  The latter stand in for a future tracker or an
    additional LTsim/PyTorch worker; they are not an oracle in a real system.
    """

    def __init__(self, length: int = 64, spec: SyntheticSequenceSpec | None = None, seed: int = 7) -> None:
        self.length = length
        self.spec = spec or SyntheticSequenceSpec()
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def _base_frame(self, generator: torch.Generator) -> Tensor:
        spec = self.spec
        height, width = spec.height, spec.width
        yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        y = yy.float() / max(1, height - 1)

        sky = torch.stack(
            (
                0.07 + 0.10 * (1.0 - y),
                0.16 + 0.16 * (1.0 - y),
                0.28 + 0.24 * (1.0 - y),
            ),
            dim=0,
        )
        road = torch.stack((0.10 + 0.08 * y, 0.12 + 0.07 * y, 0.15 + 0.05 * y), dim=0)
        frame = sky
        road_mask = yy >= int(height * 0.43)
        frame[:, road_mask] = road[:, road_mask]

        horizon = int(height * 0.43)
        _paint_rect(frame, 0, horizon - 1, width, horizon + 1, torch.tensor((0.50, 0.56, 0.60)))
        # Lane markings converge toward the horizon.
        for offset in (-1, 1):
            x_center = width // 2 + offset * width // 6
            _paint_rect(frame, x_center - 1, horizon + 5, x_center + 1, height, torch.tensor((0.72, 0.74, 0.68)))
        # Mild sensor texture makes the fixture less trivial while remaining reproducible.
        noise = torch.rand((3, height, width), generator=generator) * 0.018
        return (frame + noise).clamp(0.0, 1.0)

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        spec = self.spec
        generator = torch.Generator().manual_seed(self.seed + int(index) * 97)
        scenario_id = int(index) % len(SCENARIO_NAMES)
        sign_class = (int(index) * 3 + 1) % spec.sign_classes
        sign_patch, sign_mask = _make_sign_patch(sign_class, spec.roi_size)

        frames = []
        motion = torch.zeros((spec.window, spec.motion_features), dtype=torch.float32)
        final_sign_bbox = None
        horizon = int(spec.height * 0.43)

        for frame_index in range(spec.window):
            frame = self._base_frame(generator)
            progress = frame_index / max(1, spec.window - 1)

            # The sign grows slightly as the vehicle approaches it.
            radius = 3 + int(progress * 4)
            sign_cx = int(spec.width * (0.30 + 0.015 * progress))
            sign_cy = int(horizon - 2 + progress * 3)
            sign_size = max(8, 2 * radius + 2)
            small_sign, _ = _make_sign_patch(sign_class, sign_size)
            sx0, sy0 = sign_cx - sign_size // 2, sign_cy - sign_size // 2
            sx1, sy1 = sx0 + sign_size, sy0 + sign_size
            if 0 <= sx0 and sx1 <= spec.width and 0 <= sy0 and sy1 <= spec.height:
                frame[:, sy0:sy1, sx0:sx1] = small_sign
            final_sign_bbox = torch.tensor(
                (
                    sign_cx / spec.width,
                    sign_cy / spec.height,
                    sign_size / spec.width,
                    sign_size / spec.height,
                ),
                dtype=torch.float32,
            )

            if scenario_id == 0:
                distance, lateral, relative_speed, lane_overlap = 0.92, 0.0, 0.02, 0.0
            elif scenario_id == 1:  # pedestrian crossing
                distance = 0.72 - 0.025 * frame_index
                lateral = -0.65 + 1.30 * progress
                relative_speed = -0.12
                lane_overlap = max(0.0, 1.0 - abs(lateral) / 0.72)
                px = int(spec.width * (0.23 + 0.47 * progress))
                py = int(spec.height * (0.64 - 0.03 * progress))
                _paint_circle(frame, px, py - 5, 3, torch.tensor((0.88, 0.66, 0.47)))
                _paint_rect(frame, px - 3, py - 2, px + 4, py + 11, torch.tensor((0.16, 0.72, 0.91)))
                _paint_rect(frame, px - 6, py + 10, px - 2, py + 17, torch.tensor((0.08, 0.10, 0.16)))
                _paint_rect(frame, px + 2, py + 10, px + 6, py + 17, torch.tensor((0.08, 0.10, 0.16)))
            elif scenario_id == 2:  # vehicle braking ahead
                distance = 0.66 - 0.032 * frame_index
                lateral = 0.05
                relative_speed = -0.42
                lane_overlap = 0.92
                cx = int(spec.width * 0.52)
                cy = int(spec.height * (0.61 - 0.025 * progress))
                car_w = 12 + int(progress * 8)
                _paint_rect(frame, cx - car_w, cy - 6, cx + car_w, cy + 7, torch.tensor((0.20, 0.31, 0.43)))
                _paint_rect(frame, cx - car_w + 3, cy - 3, cx + car_w - 3, cy + 1, torch.tensor((0.33, 0.55, 0.70)))
                _paint_rect(frame, cx - car_w + 2, cy + 3, cx - car_w + 6, cy + 7, torch.tensor((0.95, 0.06, 0.04)))
                _paint_rect(frame, cx + car_w - 6, cy + 3, cx + car_w - 2, cy + 7, torch.tensor((0.95, 0.06, 0.04)))
            else:  # road blockage / work-zone barrier
                distance = 0.70 - 0.025 * frame_index
                lateral = 0.0
                relative_speed = -0.28
                lane_overlap = 0.78
                cx = spec.width // 2
                cy = int(spec.height * (0.61 - 0.02 * progress))
                barrier_w = 16 + int(progress * 14)
                _paint_rect(frame, cx - barrier_w, cy - 3, cx + barrier_w, cy + 5, torch.tensor((0.92, 0.42, 0.05)))
                for stripe_x in range(cx - barrier_w, cx + barrier_w, 8):
                    _paint_rect(frame, stripe_x, cy - 3, stripe_x + 3, cy + 5, torch.tensor((0.96, 0.88, 0.62)))

            motion[frame_index] = torch.tensor((distance, lateral, relative_speed, lane_overlap))
            frames.append(frame.clamp(0.0, 1.0))

        wide = torch.stack(frames, dim=0)
        assert final_sign_bbox is not None

        # CAM-B is represented by the known candidate crop at this stage.  A
        # production adapter can replace this with a crop from CAM-A output.
        last_frame = wide[-1]
        cx = int(final_sign_bbox[0].item() * spec.width)
        cy = int(final_sign_bbox[1].item() * spec.height)
        crop_size = max(16, int(final_sign_bbox[2].item() * spec.width * 2.5))
        x0 = max(0, min(spec.width - crop_size, cx - crop_size // 2))
        y0 = max(0, min(spec.height - crop_size, cy - crop_size // 2))
        crop = last_frame[:, y0 : y0 + crop_size, x0 : x0 + crop_size]
        cam_b = F.interpolate(crop.unsqueeze(0), size=(spec.roi_size, spec.roi_size), mode="bilinear", align_corners=False).squeeze(0)

        risk_class = (0, 2, 2, 1)[scenario_id]
        ttc = (8.0, 2.4, 1.7, 3.0)[scenario_id]
        actor_presence = torch.zeros((3,), dtype=torch.float32)
        actor_bbox = torch.zeros((3, 4), dtype=torch.float32)
        if scenario_id == 1:
            actor_presence[0] = 1.0
            actor_bbox[0] = torch.tensor((0.55, 0.68, 0.08, 0.28))
        elif scenario_id == 2:
            actor_presence[1] = 1.0
            actor_bbox[1] = torch.tensor((0.52, 0.61, 0.28, 0.20))
        elif scenario_id == 3:
            actor_presence[2] = 1.0
            actor_bbox[2] = torch.tensor((0.50, 0.61, 0.50, 0.15))
        return {
            "wide": wide,
            "cam_b": cam_b,
            "sign_objectness": torch.tensor(1.0, dtype=torch.float32),
            "sign_valid": torch.tensor(1.0, dtype=torch.float32),
            "sign_class": torch.tensor(sign_class, dtype=torch.long),
            "sign_class_valid": torch.tensor(1.0, dtype=torch.float32),
            "sign_bbox": final_sign_bbox,
            "sign_mask": sign_mask.unsqueeze(0),
            "mask_valid": torch.tensor(1.0, dtype=torch.float32),
            "risk_class": torch.tensor(risk_class, dtype=torch.long),
            "risk_valid": torch.tensor(1.0, dtype=torch.float32),
            "ttc": torch.tensor(ttc, dtype=torch.float32),
            "motion": motion,
            "actor_presence": actor_presence,
            "actor_bbox": actor_bbox,
            "actor_valid": torch.tensor(1.0, dtype=torch.float32),
            "actor_box_valid": actor_presence.clone(),
            "scenario_id": torch.tensor(scenario_id, dtype=torch.long),
        }


class ConvImageEncoder(nn.Module):
    """Tiny image encoder shared by the wide and tele branches."""

    def __init__(self, channels: int = 24, stem_channels: Tuple[int, int] = (8, 16)) -> None:
        super().__init__()
        first, second = stem_channels
        self.body = nn.Sequential(
            nn.Conv2d(3, first, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(first, second, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(second, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, images: Tensor) -> Tuple[Tensor, Tensor]:
        feature_map = self.body(images)
        vector = self.pool(feature_map).flatten(1)
        return feature_map, vector


class DualCameraPerceptionModel(nn.Module):
    """Two-camera, multi-frame model sized for a small edge-side worker.

    The default width is intentionally tiny: two ``8 -> 16 -> 24`` image
    encoders, an 8-dimensional motion projection, a 24-dimensional GRU, and
    an 8-channel mask decoder.  With the largest current TT100K vocabulary
    (221 classes), this stays below 25k trainable parameters while retaining
    the detection, actor, classification, mask, risk, and TTC heads.
    """

    def __init__(
        self,
        sign_classes: int = 4,
        risk_classes: int = 3,
        motion_features: int = 4,
        feature_channels: int = 24,
        motion_hidden: int = 8,
        temporal_hidden: int = 24,
        mask_channels: int = 8,
    ) -> None:
        super().__init__()
        self.feature_channels = feature_channels
        self.motion_hidden = motion_hidden
        self.temporal_hidden = temporal_hidden
        self.mask_channels = mask_channels
        self.wide_encoder = ConvImageEncoder(channels=feature_channels)
        self.tele_encoder = ConvImageEncoder(channels=feature_channels)

        self.sign_objectness_head = nn.Linear(feature_channels, 1)
        self.sign_box_head = nn.Linear(feature_channels, 4)
        self.actor_presence_head = nn.Linear(feature_channels, 3)
        self.actor_box_head = nn.Linear(feature_channels, 12)

        self.sign_class_head = nn.Linear(feature_channels, sign_classes)
        self.sign_mask_head = nn.Sequential(
            nn.Conv2d(feature_channels, mask_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mask_channels, 1, kernel_size=1),
        )

        self.motion_projection = nn.Sequential(nn.Linear(motion_features, motion_hidden), nn.ReLU(inplace=True))
        self.temporal = nn.GRU(
            input_size=feature_channels + motion_hidden,
            hidden_size=temporal_hidden,
            batch_first=True,
        )
        self.risk_head = nn.Linear(temporal_hidden, risk_classes)
        self.ttc_head = nn.Linear(temporal_hidden, 1)

    def forward(self, wide: Tensor, cam_b: Tensor, motion: Tensor) -> Dict[str, Tensor]:
        if wide.ndim != 5:
            raise ValueError(f"wide must be [B,T,C,H,W], got {tuple(wide.shape)}")
        if cam_b.ndim != 4:
            raise ValueError(f"cam_b must be [B,C,H,W], got {tuple(cam_b.shape)}")
        if motion.ndim != 3:
            raise ValueError(f"motion must be [B,T,F], got {tuple(motion.shape)}")

        batch, window = wide.shape[:2]
        wide_map, wide_vectors = self.wide_encoder(wide.reshape(batch * window, *wide.shape[2:]))
        wide_sequence = wide_vectors.reshape(batch, window, -1)
        latest = wide_sequence[:, -1]

        tele_map, tele_vector = self.tele_encoder(cam_b)
        temporal_input = torch.cat((wide_sequence, self.motion_projection(motion)), dim=-1)
        temporal_sequence, _ = self.temporal(temporal_input)
        temporal_latest = temporal_sequence[:, -1]

        mask_logits = self.sign_mask_head(tele_map)
        mask_logits = F.interpolate(mask_logits, size=cam_b.shape[-2:], mode="bilinear", align_corners=False)
        return {
            "sign_objectness": self.sign_objectness_head(latest).squeeze(-1),
            "sign_bbox": torch.sigmoid(self.sign_box_head(latest)),
            "actor_logits": self.actor_presence_head(latest),
            "actor_bbox": torch.sigmoid(self.actor_box_head(latest)).reshape(batch, 3, 4),
            "sign_logits": self.sign_class_head(tele_vector),
            "sign_mask_logits": mask_logits,
            "risk_logits": self.risk_head(temporal_latest),
            "ttc": F.softplus(self.ttc_head(temporal_latest)).squeeze(-1),
            "wide_features": wide_sequence,
            "temporal_features": temporal_sequence,
        }


def perception_loss(outputs: Dict[str, Tensor], targets: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """Return component losses and the weighted total."""

    def masked_mean(values: Tensor, valid: Tensor | None, reference: Tensor) -> Tensor:
        if valid is None:
            return values.mean()
        weights = valid.reshape(-1).to(device=values.device, dtype=values.dtype)
        if float(weights.sum().detach().cpu()) == 0.0:
            return reference.square().sum() * 0.0
        return (values.reshape(-1) * weights).sum() / weights.sum()

    objectness = F.binary_cross_entropy_with_logits(outputs["sign_objectness"], targets["sign_objectness"])
    sign_valid = targets.get("sign_valid", targets["sign_objectness"].detach().clamp(0.0, 1.0))
    class_valid = targets.get("sign_class_valid", sign_valid)
    bbox_per_sample = F.smooth_l1_loss(outputs["sign_bbox"], targets["sign_bbox"], reduction="none").mean(1)
    bbox = masked_mean(bbox_per_sample, sign_valid, outputs["sign_bbox"])
    sign_per_sample = F.cross_entropy(outputs["sign_logits"], targets["sign_class"], reduction="none")
    sign = masked_mean(sign_per_sample, class_valid, outputs["sign_logits"])
    mask_per_sample = F.binary_cross_entropy_with_logits(
        outputs["sign_mask_logits"], targets["sign_mask"], reduction="none"
    ).flatten(1).mean(1)
    mask = masked_mean(mask_per_sample, targets.get("mask_valid"), outputs["sign_mask_logits"])
    risk_per_sample = F.cross_entropy(outputs["risk_logits"], targets["risk_class"], reduction="none")
    risk = masked_mean(risk_per_sample, targets.get("risk_valid"), outputs["risk_logits"])
    ttc_per_sample = F.smooth_l1_loss(outputs["ttc"], targets["ttc"], reduction="none")
    ttc = masked_mean(ttc_per_sample, targets.get("risk_valid"), outputs["ttc"])
    actor_presence_per_sample = F.binary_cross_entropy_with_logits(
        outputs["actor_logits"], targets["actor_presence"], reduction="none"
    ).mean(1)
    actor_presence = masked_mean(actor_presence_per_sample, targets.get("actor_valid"), outputs["actor_logits"])
    actor_box_per_role = F.smooth_l1_loss(outputs["actor_bbox"], targets["actor_bbox"], reduction="none").mean(-1)
    actor_box = masked_mean(
        actor_box_per_role,
        targets.get("actor_box_valid"),
        outputs["actor_bbox"],
    )
    total = objectness + 0.5 * bbox + sign + mask + risk + 0.2 * ttc + actor_presence + 0.5 * actor_box
    return {
        "total": total,
        "objectness": objectness,
        "bbox": bbox,
        "sign": sign,
        "mask": mask,
        "risk": risk,
        "ttc": ttc,
        "actor_presence": actor_presence,
        "actor_box": actor_box,
    }


def move_batch(batch: Dict[str, Tensor], device: torch.device) -> Dict[str, Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def select_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested in {"cuda", "rocm"}:
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA/ROCm device was requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
