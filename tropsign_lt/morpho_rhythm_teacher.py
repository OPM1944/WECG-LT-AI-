"""Parameter-efficient morphology/rhythm teacher for single-lead ECG.

This module is deliberately a *teacher screen*, not a deployed competition
graph.  A shared overlapping stem feeds two ordinary dense-Conv branches:

* a 0.604 s morphology branch that retains P/F/QRS-scale detail;
* a 10.332 s rhythm branch that spans the complete 10 s recording.

Each branch produces one binary margin.  Their softmax-normalized scalar
mixture is the final margin, so the model avoids a large feature-concatenation
head while still allowing the two temporal scales to specialize.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rhythm_tail import RhythmMVMShape


@dataclass(frozen=True)
class MorphoRhythmTeacherResourceReport:
    variant: str
    trainable_parameters: int
    trainable_optical_macs: int
    state_tensor_bytes: int
    serialized_weights_bytes: int
    learned_mvm_count: int
    logical_mvm_vectors: int
    morphology_feature_dim: int
    rhythm_feature_dim: int
    morphology_receptive_field_samples: int
    morphology_receptive_field_seconds: float
    rhythm_receptive_field_samples: int
    rhythm_receptive_field_seconds: float
    mvm_shapes: tuple[RhythmMVMShape, ...]
    optical_linear_ratio: float = 1.0
    electronic_matrix_macs: int = 0

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["mvm_shapes"] = [shape.as_tuple() for shape in self.mvm_shapes]
        return result


class _ConvBNReLU(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int,
        *,
        stride: int,
        dilation: int,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(1, kernel),
            stride=(1, stride),
            padding=(0, padding),
            dilation=(1, dilation),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class _ResidualConvBNReLU(nn.Module):
    """Same-shape residual dense convolution."""

    def __init__(self, channels: int, kernel: int, *, dilation: int) -> None:
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel),
            stride=(1, 1),
            padding=(0, padding),
            dilation=(1, dilation),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.bn(self.conv(x)))


class MorphoRhythmTeacher(nn.Module):
    """Shared-stem dual-scale Lead-II AFIB teacher."""

    variant = "morpho_rhythm_teacher_87k"
    input_samples = 2500
    sample_rate_hz = 250
    input_channels = 2
    morphology_receptive_field_samples = 151
    rhythm_receptive_field_samples = 2583
    morphology_feature_dim = 36 * 4 * 2
    rhythm_feature_dim = 56 * 8 * 2

    def __init__(self, *, dropout: float = 0.10) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0,1)")

        # Shared high-resolution stem: 2500 -> 1250 -> 625 positions.
        self.stem1 = _ConvBNReLU(2, 20, 15, stride=2, dilation=1)
        self.stem2 = _ConvBNReLU(20, 28, 9, stride=2, dilation=1)

        # Morphology: 0.604 s receptive field at 313 temporal positions.
        self.morph1 = _ConvBNReLU(28, 36, 7, stride=2, dilation=1)
        self.morph2 = _ResidualConvBNReLU(36, 7, dilation=2)

        # Rhythm: 10.332 s receptive field.  Dilation is introduced only after
        # two dense local/mid-range stages have formed robust beat features.
        self.rhythm1 = _ConvBNReLU(28, 36, 7, stride=2, dilation=1)
        self.rhythm2 = _ConvBNReLU(36, 44, 7, stride=2, dilation=2)
        self.rhythm3 = _ConvBNReLU(44, 56, 7, stride=2, dilation=4)
        self.rhythm4 = _ResidualConvBNReLU(56, 9, dilation=8)

        self.dropout = nn.Dropout(dropout)
        self.morph_head = nn.Linear(self.morphology_feature_dim, 1)
        self.rhythm_head = nn.Linear(self.rhythm_feature_dim, 1)
        self.fusion_logits = nn.Parameter(torch.zeros(2))
        self.fusion_bias = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _ordered_avg_max(x: torch.Tensor, bins: int) -> torch.Tensor:
        average = F.adaptive_avg_pool2d(x, (1, bins)).flatten(1)
        maximum = F.adaptive_max_pool2d(x, (1, bins)).flatten(1)
        return torch.cat((average, maximum), dim=1)

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4 or tuple(x.shape[1:]) != (
            self.input_channels,
            1,
            self.input_samples,
        ):
            raise ValueError(
                "MorphoRhythmTeacher expects [batch,2,1,2500] dual-rail input; "
                f"got {tuple(x.shape)}"
            )
        if torch.any(x < -1e-6):
            raise ValueError("dual-rail teacher input must be non-negative")

    def forward_branch_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_input(x)
        shared = self.stem2(self.stem1(x))

        morphology = self.morph2(self.morph1(shared))
        morphology_feature = self._ordered_avg_max(morphology, 4)
        morphology_logit = self.morph_head(self.dropout(morphology_feature))

        rhythm = self.rhythm1(shared)
        rhythm = self.rhythm2(rhythm)
        rhythm = self.rhythm3(rhythm)
        rhythm = self.rhythm4(rhythm)
        rhythm_feature = self._ordered_avg_max(rhythm, 8)
        rhythm_logit = self.rhythm_head(self.dropout(rhythm_feature))
        return morphology_logit, rhythm_logit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        morphology_logit, rhythm_logit = self.forward_branch_logits(x)
        return self.fuse_branch_logits(morphology_logit, rhythm_logit)

    def forward_with_branches(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        morphology_logit, rhythm_logit = self.forward_branch_logits(x)
        fused = self.fuse_branch_logits(morphology_logit, rhythm_logit)
        return fused, morphology_logit, rhythm_logit

    def fuse_branch_logits(
        self,
        morphology_logit: torch.Tensor,
        rhythm_logit: torch.Tensor,
    ) -> torch.Tensor:
        weights = self.fusion_weights()
        stacked = torch.cat((morphology_logit, rhythm_logit), dim=1)
        return (stacked * weights.view(1, 2)).sum(dim=1, keepdim=True) + self.fusion_bias

    def fusion_weights(self) -> torch.Tensor:
        return torch.softmax(self.fusion_logits, dim=0)

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "input_shape": [2, 1, 2500],
            "shared_stem": [
                {"channels": [2, 20], "kernel": 15, "stride": 2},
                {"channels": [20, 28], "kernel": 9, "stride": 2},
            ],
            "morphology_branch": {
                "channels": [28, 36, 36],
                "kernels": [7, 7],
                "strides": [2, 1],
                "dilations": [1, 2],
                "bins": 4,
                "receptive_field_samples": self.morphology_receptive_field_samples,
            },
            "rhythm_branch": {
                "channels": [28, 36, 44, 56, 56],
                "kernels": [7, 7, 7, 9],
                "strides": [2, 2, 2, 1],
                "dilations": [1, 2, 4, 8],
                "bins": 8,
                "receptive_field_samples": self.rhythm_receptive_field_samples,
            },
            "fusion": "softmax-normalized scalar mixture of two branch margins",
            "learned_ops": "ordinary dense Conv2d/Linear only",
        }


def morpho_rhythm_mvm_shapes() -> tuple[RhythmMVMShape, ...]:
    # Order follows the executed graph: shared, morphology, morphology head,
    # rhythm, rhythm head.  BN folding supplies one bias column per MVM.
    return (
        RhythmMVMShape(1, 1250, 2 * 15 + 1, 20),
        RhythmMVMShape(1, 625, 20 * 9 + 1, 28),
        RhythmMVMShape(1, 313, 28 * 7 + 1, 36),
        RhythmMVMShape(1, 313, 36 * 7 + 1, 36),
        RhythmMVMShape(1, 1, MorphoRhythmTeacher.morphology_feature_dim + 1, 1),
        RhythmMVMShape(1, 313, 28 * 7 + 1, 36),
        RhythmMVMShape(1, 157, 36 * 7 + 1, 44),
        RhythmMVMShape(1, 79, 44 * 7 + 1, 56),
        RhythmMVMShape(1, 79, 56 * 9 + 1, 56),
        RhythmMVMShape(1, 1, MorphoRhythmTeacher.rhythm_feature_dim + 1, 1),
    )


def compute_morpho_rhythm_teacher_resources() -> MorphoRhythmTeacherResourceReport:
    model = MorphoRhythmTeacher()
    shapes = morpho_rhythm_mvm_shapes()
    macs = sum(
        shape.batch * shape.rows * (shape.k_with_bias - 1) * shape.outputs
        for shape in shapes
    )
    state_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in model.state_dict().values()
    )
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    return MorphoRhythmTeacherResourceReport(
        variant=model.variant,
        trainable_parameters=sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        trainable_optical_macs=int(macs),
        state_tensor_bytes=int(state_bytes),
        serialized_weights_bytes=int(buffer.tell()),
        learned_mvm_count=len(shapes),
        logical_mvm_vectors=sum(shape.batch * shape.rows for shape in shapes),
        morphology_feature_dim=model.morphology_feature_dim,
        rhythm_feature_dim=model.rhythm_feature_dim,
        morphology_receptive_field_samples=model.morphology_receptive_field_samples,
        morphology_receptive_field_seconds=(
            model.morphology_receptive_field_samples / model.sample_rate_hz
        ),
        rhythm_receptive_field_samples=model.rhythm_receptive_field_samples,
        rhythm_receptive_field_seconds=(
            model.rhythm_receptive_field_samples / model.sample_rate_hz
        ),
        mvm_shapes=shapes,
    )
