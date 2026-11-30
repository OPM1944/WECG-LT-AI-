"""LTsim-mappable TT100K candidates with multi-scale feature aggregation.

The module intentionally separates two claims:

* ``pixel_unshuffle`` is a bijective, parameter-free spatial permutation;
* the following 1x1 optical projection is a learned dimensionality reduction.

All learned Conv/Linear work has an explicit :meth:`forward_ltsim` route.  ReLU,
pixel unshuffle, pooling, concatenation and argmax remain electronic operations
under the current competition accounting contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ltsim_layers import LTSimMVMRunner
from .model import fold_conv_bn


@dataclass(frozen=True)
class OpticalMVMShape:
    """Gazelle shape ``(batch, rows, K_with_bias, outputs)``."""

    batch: int
    rows: int
    k_with_bias: int
    outputs: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.batch, self.rows, self.k_with_bias, self.outputs)


@dataclass(frozen=True)
class PatchPyramidResourceReport:
    variant: str
    trainable_parameters: int
    trainable_optical_macs: int
    state_tensor_bytes: int
    serialized_weights_bytes: int
    learned_mvm_count: int
    feature_dim: int
    mvm_shapes: tuple[OpticalMVMShape, ...]
    optical_linear_ratio: float = 1.0
    electronic_matrix_macs: int = 0

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["mvm_shapes"] = [shape.as_tuple() for shape in self.mvm_shapes]
        return result


class _PatchPyramidBase(nn.Module):
    image_size = 64
    in_channels = 3
    num_classes = 35
    variant: str
    feature_dim: int

    def _optical_conv(
        self,
        x: torch.Tensor,
        index: int,
        runner: LTSimMVMRunner,
    ) -> torch.Tensor:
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
        return self.relu(x)

    def _optical_head(
        self,
        features: torch.Tensor,
        runner: LTSimMVMRunner,
    ) -> torch.Tensor:
        return runner.linear(
            features,
            self.head.weight.detach().t().contiguous(),
            self.head.bias.detach(),
        )

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "image_size": self.image_size,
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "feature_dim": self.feature_dim,
            "electronic_ops": [
                "relu",
                "pooling",
                "concatenation",
                "argmax",
            ],
            "learned_linear_ops": "all routed through LTsim Conv/Linear MVM",
        }


class PyramidTailR32(_PatchPyramidBase):
    """Low-risk 48,235-parameter candidate retaining the proven early trunk."""

    variant = "pyramid_tail_r32"
    feature_dim = 256
    num_conv_layers = 5

    def __init__(self, *, num_classes: int = 35) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        channels = (16, 24, 32, 48, 32)
        kernels = (4, 3, 3, 3, 3)
        strides = (2, 2, 2, 1, 2)
        paddings = (1, 1, 1, 1, 1)
        inputs = (3, *channels[:-1])
        for index, values in enumerate(
            zip(inputs, channels, kernels, strides, paddings), start=1
        ):
            in_channels, out_channels, kernel, stride, padding = values
            setattr(
                self,
                f"conv{index}",
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel,
                    stride=stride,
                    padding=padding,
                    bias=True,
                ),
            )
            setattr(self, f"bn{index}", nn.BatchNorm2d(out_channels))
        self.relu = nn.ReLU()
        self.head = nn.Linear(self.feature_dim, self.num_classes)

    @staticmethod
    def _aggregate(h4: torch.Tensor, h5: torch.Tensor) -> torch.Tensor:
        h4_pyramid = F.adaptive_max_pool2d(h4, (2, 2)).flatten(1)
        h5_avg = F.adaptive_avg_pool2d(h5, (1, 1)).flatten(1)
        h5_max = F.adaptive_max_pool2d(h5, (1, 1)).flatten(1)
        return torch.cat((h4_pyramid, h5_avg, h5_max), dim=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        for index in range(1, 5):
            x = self.relu(getattr(self, f"bn{index}")(getattr(self, f"conv{index}")(x)))
        h4 = x
        h5 = self.relu(self.bn5(self.conv5(h4)))
        return self._aggregate(h4, h5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    @torch.no_grad()
    def forward_ltsim(self, x: torch.Tensor, runner: LTSimMVMRunner) -> torch.Tensor:
        for index in range(1, 5):
            x = self._optical_conv(x, index, runner)
        h4 = x
        h5 = self._optical_conv(h4, 5, runner)
        return self._optical_head(self._aggregate(h4, h5), runner)


class PatchPyramid53K(_PatchPyramidBase):
    """Patch-permutation candidate with 52,979 parameters and seven MVMs."""

    variant = "patch_pyramid_53k"
    feature_dim = 240
    num_conv_layers = 6

    def __init__(self, *, num_classes: int = 35) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        channels = (16, 24, 32, 48, 48, 24)
        kernels = (1, 1, 1, 3, 3, 1)
        inputs = (12, 64, 96, 32, 48, 192)
        paddings = (0, 0, 0, 1, 1, 0)
        for index, values in enumerate(
            zip(inputs, channels, kernels, paddings), start=1
        ):
            in_channels, out_channels, kernel, padding = values
            setattr(
                self,
                f"conv{index}",
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel,
                    stride=1,
                    padding=padding,
                    bias=True,
                ),
            )
            setattr(self, f"bn{index}", nn.BatchNorm2d(out_channels))
        self.relu = nn.ReLU()
        self.head = nn.Linear(self.feature_dim, self.num_classes)

    @staticmethod
    def _space_to_depth(x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("space-to-depth requires even spatial dimensions")
        return F.pixel_unshuffle(x, 2)

    @staticmethod
    def _aggregate(h8: torch.Tensor, h4: torch.Tensor) -> torch.Tensor:
        h8_pyramid = F.adaptive_max_pool2d(h8, (2, 2)).flatten(1)
        h4_avg = F.adaptive_avg_pool2d(h4, (1, 1)).flatten(1)
        h4_max = F.adaptive_max_pool2d(h4, (1, 1)).flatten(1)
        return torch.cat((h8_pyramid, h4_avg, h4_max), dim=1)

    def architecture_dict(self) -> dict[str, Any]:
        result = super().architecture_dict()
        result["electronic_ops"].insert(0, "pixel_unshuffle (bijective permutation only)")
        result["compression_note"] = (
            "The 1x1 projection after each pixel unshuffle is lossy learned compression; "
            "only pixel unshuffle itself is lossless."
        )
        return result

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(self._space_to_depth(x))))
        x = self.relu(self.bn2(self.conv2(self._space_to_depth(x))))
        x = self.relu(self.bn3(self.conv3(self._space_to_depth(x))))
        x = self.relu(self.bn4(self.conv4(x)))
        h8 = self.relu(self.bn5(self.conv5(x)))
        h4 = self.relu(self.bn6(self.conv6(self._space_to_depth(h8))))
        return self._aggregate(h8, h4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    @torch.no_grad()
    def forward_ltsim(self, x: torch.Tensor, runner: LTSimMVMRunner) -> torch.Tensor:
        x = self._optical_conv(self._space_to_depth(x), 1, runner)
        x = self._optical_conv(self._space_to_depth(x), 2, runner)
        x = self._optical_conv(self._space_to_depth(x), 3, runner)
        x = self._optical_conv(x, 4, runner)
        h8 = self._optical_conv(x, 5, runner)
        h4 = self._optical_conv(self._space_to_depth(h8), 6, runner)
        return self._optical_head(self._aggregate(h8, h4), runner)


PATCH_PYRAMID_VARIANTS = ("pyramid_tail_r32", "patch_pyramid_53k")


def build_patch_pyramid_model(
    variant: str,
    *,
    num_classes: int = 35,
) -> _PatchPyramidBase:
    normalized = variant.strip().lower().replace("-", "_")
    if normalized == "pyramid_tail_r32":
        return PyramidTailR32(num_classes=num_classes)
    if normalized == "patch_pyramid_53k":
        return PatchPyramid53K(num_classes=num_classes)
    raise ValueError(f"unknown patch-pyramid variant: {variant!r}")


def patch_pyramid_mvm_shapes(variant: str) -> tuple[OpticalMVMShape, ...]:
    normalized = variant.strip().lower().replace("-", "_")
    if normalized == "pyramid_tail_r32":
        raw = (
            (1, 32 * 32, 3 * 4 * 4 + 1, 16),
            (1, 16 * 16, 16 * 3 * 3 + 1, 24),
            (1, 8 * 8, 24 * 3 * 3 + 1, 32),
            (1, 8 * 8, 32 * 3 * 3 + 1, 48),
            (1, 4 * 4, 48 * 3 * 3 + 1, 32),
            (1, 1, 256 + 1, 35),
        )
    elif normalized == "patch_pyramid_53k":
        raw = (
            (1, 32 * 32, 12 + 1, 16),
            (1, 16 * 16, 64 + 1, 24),
            (1, 8 * 8, 96 + 1, 32),
            (1, 8 * 8, 32 * 3 * 3 + 1, 48),
            (1, 8 * 8, 48 * 3 * 3 + 1, 48),
            (1, 4 * 4, 192 + 1, 24),
            (1, 1, 240 + 1, 35),
        )
    else:
        raise ValueError(f"unknown patch-pyramid variant: {variant!r}")
    return tuple(OpticalMVMShape(*values) for values in raw)


def _state_tensor_bytes(model: nn.Module) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values())


def _serialized_weights_bytes(model: nn.Module) -> int:
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    return int(buffer.tell())


def compute_patch_pyramid_resources(variant: str) -> PatchPyramidResourceReport:
    model = build_patch_pyramid_model(variant)
    shapes = patch_pyramid_mvm_shapes(variant)
    macs = sum(
        shape.batch * shape.rows * (shape.k_with_bias - 1) * shape.outputs
        for shape in shapes
    )
    return PatchPyramidResourceReport(
        variant=model.variant,
        trainable_parameters=sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        trainable_optical_macs=int(macs),
        state_tensor_bytes=_state_tensor_bytes(model),
        serialized_weights_bytes=_serialized_weights_bytes(model),
        learned_mvm_count=len(shapes),
        feature_dim=model.feature_dim,
        mvm_shapes=shapes,
    )
