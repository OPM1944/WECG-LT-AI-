"""Tile-aligned tiny optical network for the NoiseCode-LT branch."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any

import torch
import torch.nn as nn

from .ltsim_layers import LTSimMVMRunner
from .model import fold_conv_bn


@dataclass(frozen=True)
class TileCodeNetSpec:
    in_channels: int = 3
    image_size: int = 48
    channels: tuple[int, int, int, int] = (16, 24, 32, 48)
    code_bits: int = 64
    pooled_hw: int = 2


@dataclass(frozen=True)
class TileCodeMACReport:
    trainable_optical_macs: int
    decoder_optical_macs: int
    relu_ops: int
    maxpool_output_values: int
    optical_linear_ratio: float = 1.0

    @property
    def one_shot_optical_macs(self) -> int:
        return self.trainable_optical_macs

    @property
    def decision_optical_macs(self) -> int:
        return self.decoder_optical_macs


class _TileOpticalBase(nn.Module):
    def __init__(self, spec: TileCodeNetSpec, output_dim: int) -> None:
        super().__init__()
        if spec.image_size != 48:
            raise ValueError("the audited TileCodeNet contract currently requires 48x48 input")
        if spec.pooled_hw <= 0:
            raise ValueError("pooled_hw must be positive")
        c1, c2, c3, c4 = spec.channels
        self.spec = spec
        self.output_dim = int(output_dim)
        self.conv1 = nn.Conv2d(spec.in_channels, c1, 4, stride=2, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(c1)
        self.conv2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, 3, stride=1, padding=1, bias=True)
        self.bn3 = nn.BatchNorm2d(c3)
        self.conv4 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=True)
        self.bn4 = nn.BatchNorm2d(c4)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool2d((spec.pooled_hw, spec.pooled_hw))
        self.flatten_dim = c4 * spec.pooled_hw * spec.pooled_hw
        self.head = nn.Linear(self.flatten_dim, self.output_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        for index in range(1, 5):
            x = self.relu(getattr(self, f"bn{index}")(getattr(self, f"conv{index}")(x)))
        x = self.pool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    @torch.no_grad()
    def forward_ltsim(
        self,
        x: torch.Tensor,
        runner: LTSimMVMRunner,
        *,
        collect_relu_masks: bool = False,
        return_preacts: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | dict[str, Any]:
        masks: list[torch.Tensor] = []
        preacts: list[torch.Tensor] = []
        layer_names: list[str] = []
        for index in range(1, 5):
            conv = getattr(self, f"conv{index}")
            bn = getattr(self, f"bn{index}")
            weight, bias = fold_conv_bn(conv, bn)
            x = runner.conv2d_params(
                x,
                weight,
                bias,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
            )
            if collect_relu_masks or return_preacts:
                masks.append(x > 0)
            if return_preacts:
                preacts.append(x)
                layer_names.append(f"conv{index}")
            x = self.relu(x)
        x = torch.flatten(self.pool(x), 1)
        logits = runner.linear(x, self.head.weight.detach().t().contiguous(), self.head.bias.detach())
        if return_preacts:
            return {
                "logits": logits,
                "masks": masks,
                "preacts": preacts,
                "layer_names": layer_names,
            }
        if collect_relu_masks:
            return logits, masks
        return logits

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "spec": asdict(self.spec),
            "output_dim": self.output_dim,
            "flatten_dim": self.flatten_dim,
        }


class TileCodeNet(_TileOpticalBase):
    """48x48 trunk with a 64-bit optical code head by default."""

    def __init__(self, spec: TileCodeNetSpec | None = None) -> None:
        spec = spec or TileCodeNetSpec()
        super().__init__(spec, spec.code_bits)

    def forward_code_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


class TileSoftmaxNet(_TileOpticalBase):
    """Matched ordinary K-way head used as the clean-accuracy control."""

    def __init__(self, num_classes: int, spec: TileCodeNetSpec | None = None) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        super().__init__(spec or TileCodeNetSpec(), int(num_classes))
        self.num_classes = int(num_classes)


def _conv_output(size: int, kernel: int, stride: int, padding: int) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def compute_tile_code_macs(
    spec: TileCodeNetSpec | None = None,
    *,
    decoder_outputs: int = 48,
) -> TileCodeMACReport:
    spec = spec or TileCodeNetSpec()
    c1, c2, c3, c4 = spec.channels
    h1 = _conv_output(spec.image_size, 4, 2, 1)
    h2 = _conv_output(h1, 3, 2, 1)
    h3 = _conv_output(h2, 3, 1, 1)
    h4 = _conv_output(h3, 3, 2, 1)
    conv1 = h1 * h1 * c1 * spec.in_channels * 4 * 4
    conv2 = h2 * h2 * c2 * c1 * 3 * 3
    conv3 = h3 * h3 * c3 * c2 * 3 * 3
    conv4 = h4 * h4 * c4 * c3 * 3 * 3
    head = c4 * spec.pooled_hw * spec.pooled_hw * spec.code_bits
    decoder = (2 * spec.code_bits) * decoder_outputs
    relu_ops = h1 * h1 * c1 + h2 * h2 * c2 + h3 * h3 * c3 + h4 * h4 * c4
    return TileCodeMACReport(
        trainable_optical_macs=int(conv1 + conv2 + conv3 + conv4 + head),
        decoder_optical_macs=int(decoder),
        relu_ops=int(relu_ops),
        maxpool_output_values=int(c4 * spec.pooled_hw * spec.pooled_hw),
    )


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def tensor_state_bytes(model: nn.Module, *, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters() if parameter.requires_grad)
    return sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values())


def serialized_state_dict_bytes(model: nn.Module) -> int:
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    return int(buffer.tell())
