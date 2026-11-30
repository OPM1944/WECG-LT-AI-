"""Pure-PyTorch accuracy-ceiling teacher utilities for TT100K object ROIs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


@dataclass(frozen=True)
class AccuracyTeacherSpec:
    architecture: str = "resnet34"
    num_classes: int = 35
    high_resolution_stem: bool = False

    def __post_init__(self) -> None:
        if self.architecture not in {"resnet18", "resnet34"}:
            raise ValueError("teacher architecture must be resnet18 or resnet34")
        if self.num_classes < 2:
            raise ValueError("teacher needs at least two classes")

    @property
    def layers(self) -> tuple[int, int, int, int]:
        return (2, 2, 2, 2) if self.architecture == "resnet18" else (3, 4, 6, 3)


class AccuracyTeacherResNet(nn.Module):
    """Torchvision-state-compatible ResNet without a torchvision dependency."""

    def __init__(self, spec: AccuracyTeacherSpec) -> None:
        super().__init__()
        self.spec = spec
        stem_stride = 1 if spec.high_resolution_stem else 2
        self.inplanes = 64
        self.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=7,
            stride=stem_stride,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = (
            nn.Identity()
            if spec.high_resolution_stem
            else nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        blocks = spec.layers
        self.layer1 = self._make_layer(64, blocks[0], stride=1)
        self.layer2 = self._make_layer(128, blocks[1], stride=2)
        self.layer3 = self._make_layer(256, blocks[2], stride=2)
        self.layer4 = self._make_layer(512, blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, spec.num_classes)
        self._initialize_weights()

    def _make_layer(self, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.inplanes, out_channels, stride)]
        self.inplanes = out_channels
        layers.extend(BasicBlock(self.inplanes, out_channels) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward_features(self, x: Tensor) -> Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return torch.flatten(self.avgpool(x), 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(self.forward_features(x))

    def architecture_dict(self) -> dict[str, Any]:
        return asdict(self.spec)


def load_imagenet_resnet_weights(
    model: AccuracyTeacherResNet,
    checkpoint: str | Path,
) -> dict[str, Any]:
    path = Path(checkpoint)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError("ImageNet teacher checkpoint must be a state dictionary")
    state = {str(key): value for key, value in state.items() if not str(key).startswith("fc.")}
    incompatible = model.load_state_dict(state, strict=False)
    missing = sorted(incompatible.missing_keys)
    unexpected = sorted(incompatible.unexpected_keys)
    if missing != ["fc.bias", "fc.weight"] or unexpected:
        raise ValueError(
            f"pretrained state mismatch: missing={missing}, unexpected={unexpected}"
        )
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


@dataclass(frozen=True)
class BatchAugmentSpec:
    degrees: float = 10.0
    translate: float = 0.06
    scale_min: float = 0.90
    scale_max: float = 1.10
    brightness: float = 0.15
    contrast: float = 0.15
    blur_probability: float = 0.10


def augment_batch(x: Tensor, spec: BatchAugmentSpec) -> Tensor:
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError("teacher augmentation expects [B,3,H,W]")
    batch = x.shape[0]
    device = x.device
    dtype = x.dtype
    angle = (torch.rand(batch, device=device, dtype=dtype) * 2.0 - 1.0) * (
        spec.degrees * torch.pi / 180.0
    )
    scale = torch.empty(batch, device=device, dtype=dtype).uniform_(
        spec.scale_min, spec.scale_max
    )
    cosine = torch.cos(angle) * scale
    sine = torch.sin(angle) * scale
    theta = torch.zeros((batch, 2, 3), device=device, dtype=dtype)
    theta[:, 0, 0] = cosine
    theta[:, 0, 1] = -sine
    theta[:, 1, 0] = sine
    theta[:, 1, 1] = cosine
    theta[:, :, 2] = torch.empty((batch, 2), device=device, dtype=dtype).uniform_(
        -spec.translate, spec.translate
    )
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    brightness = torch.empty((batch, 1, 1, 1), device=device, dtype=dtype).uniform_(
        1.0 - spec.brightness, 1.0 + spec.brightness
    )
    contrast = torch.empty((batch, 1, 1, 1), device=device, dtype=dtype).uniform_(
        1.0 - spec.contrast, 1.0 + spec.contrast
    )
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean
    x = x * brightness
    if spec.blur_probability > 0.0:
        mask = (
            torch.rand((batch, 1, 1, 1), device=device) < spec.blur_probability
        ).to(dtype)
        blurred = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        x = mask * blurred + (1.0 - mask) * x
    return x.clamp_(0.0, 1.0)


def normalize_imagenet(x: Tensor) -> Tensor:
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def confusion_metrics(confusion: Tensor) -> dict[str, Any]:
    matrix = confusion.to(torch.float64).cpu()
    true_positive = matrix.diag()
    support = matrix.sum(dim=1)
    predicted = matrix.sum(dim=0)
    precision = true_positive / predicted.clamp_min(1.0)
    recall = true_positive / support.clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-12)
    valid = support > 0
    return {
        "accuracy": float(true_positive.sum() / support.sum().clamp_min(1.0)),
        "macro_f1": float(f1[valid].mean()) if bool(valid.any()) else 0.0,
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "per_class_support": support.to(torch.int64).tolist(),
        "confusion_matrix": matrix.to(torch.int64).tolist(),
    }


@torch.no_grad()
def evaluate_teacher(
    model: nn.Module,
    loader,
    *,
    device: torch.device,
    num_classes: int,
    amp: bool,
) -> dict[str, Any]:
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    loss_sum = 0.0
    total = 0
    for images, labels in loader:
        images = normalize_imagenet(images.to(device, non_blocking=True))
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
        prediction = logits.argmax(dim=1)
        indices = labels * num_classes + prediction
        confusion += torch.bincount(indices, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        )
        total += int(labels.numel())
        loss_sum += float(loss.item()) * int(labels.numel())
    metrics = confusion_metrics(confusion)
    metrics["loss"] = loss_sum / max(total, 1)
    metrics["samples"] = total
    return metrics


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
