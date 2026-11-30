"""Tiny LTsim-mappable single-lead ECG classifiers.

The electrical ECG lead is encoded as two non-negative rails before entering
the optical graph.  Every learned Conv/Linear operation has an explicit LTsim
MVM route; only pointwise ReLU, temporal pooling, concatenation and argmax are
left outside the matrix engine.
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
class RhythmMVMShape:
    """Gazelle shape ``(batch, rows, K_with_bias, outputs)``."""

    batch: int
    rows: int
    k_with_bias: int
    outputs: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.batch, self.rows, self.k_with_bias, self.outputs)


@dataclass(frozen=True)
class RhythmTailResourceReport:
    variant: str
    trainable_parameters: int
    trainable_optical_macs: int
    state_tensor_bytes: int
    serialized_weights_bytes: int
    learned_mvm_count: int
    logical_mvm_vectors: int
    feature_dim: int
    receptive_field_samples: int
    receptive_field_seconds: float
    mvm_shapes: tuple[RhythmMVMShape, ...]
    optical_linear_ratio: float = 1.0
    electronic_matrix_macs: int = 0

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["mvm_shapes"] = [shape.as_tuple() for shape in self.mvm_shapes]
        return result


@dataclass(frozen=True)
class RhythmTailSpec:
    variant: str
    channels: tuple[int, ...]
    kernels: tuple[int, ...]
    strides: tuple[int, ...]
    dilations: tuple[int, ...]
    taps: tuple[tuple[int, int], ...]
    temporal_unshuffle: int = 1
    pool_after: tuple[int, ...] = ()
    aggregation: str = "multiscale_avg_max"
    fixed_mean_bins: int = 0
    tied_signed_first_layer: bool = False
    conv_bias: bool = True
    default_num_classes: int = 2


RHYTHM_TAIL_SPECS: dict[str, RhythmTailSpec] = {
    # Dense-MVM-friendly, serial local/mid/global rhythm candidates.  Their
    # first optical layer consumes the two non-negative deployment rails but
    # owns one signed kernel: the physical matrix is materialized as [W, -W].
    # This preserves the exact signed-lead function and parameter count while
    # charging the real dual-rail K dimension to LTsim/Gazelle.
    "rhythm_dense_s": RhythmTailSpec(
        variant="rhythm_dense_s",
        channels=(16, 24),
        kernels=(41, 21),
        strides=(20, 2),
        dilations=(1, 3),
        taps=(),
        pool_after=(0,),
        aggregation="final_fixed_mean",
        fixed_mean_bins=8,
        tied_signed_first_layer=True,
        conv_bias=False,
        default_num_classes=1,
    ),
    "rhythm_dense_m": RhythmTailSpec(
        variant="rhythm_dense_m",
        channels=(16, 32, 48),
        kernels=(41, 15, 7),
        strides=(20, 2, 1),
        dilations=(1, 1, 4),
        taps=(),
        pool_after=(0,),
        aggregation="final_fixed_mean",
        fixed_mean_bins=8,
        tied_signed_first_layer=True,
        conv_bias=False,
        default_num_classes=1,
    ),
    # One pre-registered accuracy-rescue arm for Dense-M.  The smaller stride
    # keeps overlapping 132 ms windows; dilation five restores an approximately
    # ten-second final receptive field after the denser stem.
    "rhythm_dense_m_s16": RhythmTailSpec(
        variant="rhythm_dense_m_s16",
        channels=(16, 32, 48),
        kernels=(33, 15, 7),
        strides=(16, 2, 1),
        dilations=(1, 1, 5),
        taps=(),
        pool_after=(0,),
        aggregation="final_fixed_mean",
        fixed_mean_bins=8,
        tied_signed_first_layer=True,
        conv_bias=False,
        default_num_classes=1,
    ),
    "rhythm_dense_l": RhythmTailSpec(
        variant="rhythm_dense_l",
        channels=(24, 48, 64),
        kernels=(41, 15, 9),
        strides=(20, 2, 1),
        dilations=(1, 1, 3),
        taps=(),
        pool_after=(0,),
        aggregation="final_fixed_mean",
        fixed_mean_bins=8,
        tied_signed_first_layer=True,
        conv_bias=False,
        default_num_classes=1,
    ),
    "rhythm_tail_10k": RhythmTailSpec(
        variant="rhythm_tail_10k",
        channels=(8, 16, 16, 24, 24),
        kernels=(15, 9, 7, 7, 7),
        strides=(2, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        # (zero-based layer index, temporal bins); avg and max are concatenated.
        taps=((2, 4), (4, 4)),
    ),
    # Score-constrained nested extensions of the selected 10k deployment
    # graph.  Conv1--Conv5 and the first 320 head inputs are exactly the
    # existing model; the final narrow layer is a long-range graph-polynomial
    # residual on the length-79 path.  With its extra head columns set to zero
    # every blade candidate represents the frozen 10k function exactly, so a
    # failed experiment can be dropped without changing the competition model.
    #
    # The dilation-10, seven-tap kernel spans offsets -30..30 on that path and
    # raises the end-to-end receptive field from 535 to 2455 samples (9.82 s).
    # Training code may project this last kernel to the temporal zero-sum
    # subspace, making it a residual/irregularity filter rather than another
    # copy of the already available local and constant modes.
    "rhythm_blade2": RhythmTailSpec(
        variant="rhythm_blade2",
        channels=(8, 16, 16, 24, 24, 2),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 10),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
    "rhythm_blade4": RhythmTailSpec(
        variant="rhythm_blade4",
        channels=(8, 16, 16, 24, 24, 4),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 10),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
    "rhythm_blade8": RhythmTailSpec(
        variant="rhythm_blade8",
        channels=(8, 16, 16, 24, 24, 8),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 10),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
    "rhythm_blade12": RhythmTailSpec(
        variant="rhythm_blade12",
        channels=(8, 16, 16, 24, 24, 12),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 10),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
    # One-layer-at-a-time backbone restrictions of the selected Blade2 graph.
    # These variants exist only at real Gazelle latency steps.  They preserve
    # the same kernels, temporal graph, taps and two-state long-context branch;
    # a dedicated reachability/observability surgery chooses which source
    # coordinates populate the narrower dense layer.
    "rhythm_blade2_c2_14": RhythmTailSpec(
        variant="rhythm_blade2_c2_14",
        channels=(8, 14, 16, 24, 24, 2),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 10),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
    "rhythm_blade2_c3_14": RhythmTailSpec(
        variant="rhythm_blade2_c3_14",
        channels=(8, 16, 14, 24, 24, 2),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 10),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
    "rhythm_blade2_c4_22": RhythmTailSpec(
        variant="rhythm_blade2_c4_22",
        channels=(8, 16, 16, 22, 24, 2),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 10),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
    "rhythm_blade2_c5_22": RhythmTailSpec(
        variant="rhythm_blade2_c5_22",
        channels=(8, 16, 16, 24, 22, 2),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 10),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
    "rhythm_tail_13k": RhythmTailSpec(
        variant="rhythm_tail_13k",
        channels=(8, 12, 16, 20, 24, 24),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 8),
        # Preserve coarse early morphology and eight ordered late rhythm bins.
        taps=((3, 4), (5, 8)),
    ),
    # Width-only scale-ups of the six-MVM 10k deployment graph.  They are
    # deliberately separate from the deeper 13k arm: competition selection
    # must trade validation accuracy against licensed Gazelle shape latency,
    # rather than assuming that fewer parameters are always better.
    "rhythm_tail_20k": RhythmTailSpec(
        variant="rhythm_tail_20k",
        channels=(12, 20, 24, 32, 32),
        kernels=(15, 9, 7, 7, 7),
        strides=(2, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 4), (4, 4)),
    ),
    "rhythm_tail_30k": RhythmTailSpec(
        variant="rhythm_tail_30k",
        channels=(12, 24, 32, 40, 40),
        kernels=(15, 9, 7, 7, 7),
        strides=(2, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 4), (4, 4)),
    ),
    "rhythm_tail_38k": RhythmTailSpec(
        variant="rhythm_tail_38k",
        channels=(16, 24, 32, 48, 48),
        kernels=(15, 9, 7, 7, 7),
        strides=(2, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 4), (4, 4)),
    ),
    # Lossless temporal patch-merging candidates.  Temporal unshuffle only
    # permutes samples into channels; it does not discard ECG samples or add
    # an electronic matrix operation.  Capacity is then concentrated in the
    # cheaper low-row-count tail.
    "rhythm_patch2_12k": RhythmTailSpec(
        variant="rhythm_patch2_12k",
        channels=(8, 12, 16, 24, 32),
        kernels=(1, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=2,
    ),
    "rhythm_patch4_12k": RhythmTailSpec(
        variant="rhythm_patch4_12k",
        channels=(8, 12, 16, 24, 32),
        kernels=(1, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=4,
    ),
    "rhythm_patch2_21k": RhythmTailSpec(
        variant="rhythm_patch2_21k",
        channels=(12, 16, 24, 32, 40),
        kernels=(1, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=2,
    ),
    "rhythm_patch4_21k": RhythmTailSpec(
        variant="rhythm_patch4_21k",
        channels=(12, 16, 24, 32, 40),
        kernels=(1, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=4,
    ),
    "rhythm_patch2_30k": RhythmTailSpec(
        variant="rhythm_patch2_30k",
        channels=(12, 20, 24, 40, 52),
        kernels=(1, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=2,
    ),
    "rhythm_patch4_30k": RhythmTailSpec(
        variant="rhythm_patch4_30k",
        channels=(12, 20, 24, 40, 52),
        kernels=(1, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=4,
    ),
    "rhythm_patch2_42k": RhythmTailSpec(
        variant="rhythm_patch2_42k",
        channels=(12, 24, 32, 48, 60),
        kernels=(1, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=2,
    ),
    "rhythm_patch4_42k": RhythmTailSpec(
        variant="rhythm_patch4_42k",
        channels=(12, 24, 32, 48, 60),
        kernels=(1, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=4,
    ),
    # Hybrid layouts: retain the factor-4 lossless patch stem but keep the
    # final temporal resolution at 79 positions (overall downsample 32).  A
    # short k=3 optical stem mixes adjacent patches before the later tail.
    "rhythm_patch4s32_12k": RhythmTailSpec(
        variant="rhythm_patch4s32_12k",
        channels=(8, 12, 16, 24, 32),
        kernels=(3, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=4,
    ),
    "rhythm_patch4s32_21k": RhythmTailSpec(
        variant="rhythm_patch4s32_21k",
        channels=(12, 16, 24, 32, 40),
        kernels=(3, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=4,
    ),
    "rhythm_patch4s32_30k": RhythmTailSpec(
        variant="rhythm_patch4s32_30k",
        channels=(12, 20, 24, 40, 52),
        kernels=(3, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=4,
    ),
    "rhythm_patch4s32_42k": RhythmTailSpec(
        variant="rhythm_patch4s32_42k",
        channels=(12, 24, 32, 48, 60),
        kernels=(3, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=4,
    ),
    # Training-only wide anchor for nested structured pruning.  Its topology
    # exactly matches the patch2 deployment family, so selected output
    # channels and their downstream input slices can be copied into 42k,
    # 21k and 12k dense students without introducing sparse runtime masks.
    "rhythm_patch2_98k": RhythmTailSpec(
        variant="rhythm_patch2_98k",
        channels=(24, 40, 56, 72, 80),
        kernels=(1, 9, 7, 7, 7),
        strides=(1, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 8), (4, 8)),
        temporal_unshuffle=2,
    ),
    "rhythm_tail_92k": RhythmTailSpec(
        variant="rhythm_tail_92k",
        channels=(24, 40, 56, 72, 72),
        kernels=(15, 9, 7, 7, 7),
        strides=(2, 2, 2, 2, 2),
        dilations=(1, 1, 1, 2, 4),
        taps=((2, 4), (4, 4)),
    ),
    # Parameter-matched counterfactual to ``rhythm_tail_92k``.  Instead of
    # spending most of the budget on width inside the same 2.14 s receptive
    # field, retain a sixth dilated stage and aggregate morphology, mid-range
    # rhythm and ordered long-context features.  This is a training teacher,
    # so the experiment asks whether capacity placement -- not parameter
    # count alone -- is the limiting factor.
    "rhythm_context_92k": RhythmTailSpec(
        variant="rhythm_context_92k",
        channels=(16, 32, 40, 56, 64, 72),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 8),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
    # Single-variable counterfactual to ``rhythm_context_92k``.  Parameter
    # count, MACs, MVM shapes and taps are identical; only the last dilation
    # increases from 8 to 10 so the theoretical context spans 9.82 seconds
    # instead of 8.28 seconds.  This isolates full-window coverage from width,
    # depth and optimization changes.
    "rhythm_context10_92k": RhythmTailSpec(
        variant="rhythm_context10_92k",
        channels=(16, 32, 40, 56, 64, 72),
        kernels=(15, 9, 7, 7, 7, 7),
        strides=(2, 2, 2, 2, 2, 1),
        dilations=(1, 1, 1, 2, 4, 10),
        taps=((2, 4), (4, 4), (5, 8)),
    ),
}

RHYTHM_TAIL_VARIANTS = tuple(RHYTHM_TAIL_SPECS)


class DualRailSignedConv2d(nn.Module):
    """A signed 1-D kernel materialized as ``[W, -W]`` on two input rails.

    Only ``signed_weight`` is trainable.  The ``weight`` property exposes the
    exact physical two-rail matrix expected by BN folding, strict QAT and the
    LTsim runner.  Symmetric per-output quantization therefore preserves the
    tied anti-symmetry without an electronic subtraction.
    """

    def __init__(
        self,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int,
        padding: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.in_channels = 2
        self.out_channels = int(out_channels)
        self.kernel_size = (1, int(kernel_size))
        self.stride = (1, int(stride))
        self.padding = (0, int(padding))
        self.dilation = (1, int(dilation))
        self.groups = 1
        self.bias = None
        self.signed_weight = nn.Parameter(
            torch.empty(self.out_channels, 1, 1, int(kernel_size))
        )
        nn.init.kaiming_uniform_(self.signed_weight, a=5**0.5)

    @property
    def weight(self) -> torch.Tensor:
        return torch.cat((self.signed_weight, -self.signed_weight), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x,
            self.weight,
            None,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )


class RhythmTail(nn.Module):
    """Dense, tile-friendly 1-D rhythm model expressed with Conv2d MVMs."""

    input_samples = 2500
    sample_rate_hz = 250
    input_channels = 2

    def __init__(
        self,
        *,
        variant: str = "rhythm_tail_13k",
        num_classes: int | None = None,
    ) -> None:
        super().__init__()
        normalized = _normalize_variant(variant)
        self.spec = RHYTHM_TAIL_SPECS[normalized]
        self.variant = normalized
        self.num_classes = int(
            self.spec.default_num_classes if num_classes is None else num_classes
        )
        self.num_conv_layers = len(self.spec.channels)

        inputs = (
            self.input_channels * self.spec.temporal_unshuffle,
            *self.spec.channels[:-1],
        )
        for index, values in enumerate(
            zip(
                inputs,
                self.spec.channels,
                self.spec.kernels,
                self.spec.strides,
                self.spec.dilations,
            ),
            start=1,
        ):
            in_channels, out_channels, kernel, stride, dilation = values
            padding = dilation * (kernel - 1) // 2
            if index == 1 and self.spec.tied_signed_first_layer:
                if in_channels != 2:
                    raise ValueError("tied signed first layer requires exactly two rails")
                conv: nn.Module = DualRailSignedConv2d(
                    out_channels,
                    kernel,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                )
            else:
                conv = nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=(1, kernel),
                    stride=(1, stride),
                    padding=(0, padding),
                    dilation=(1, dilation),
                    bias=self.spec.conv_bias,
                )
            setattr(self, f"conv{index}", conv)
            setattr(self, f"bn{index}", nn.BatchNorm2d(out_channels))
        self.relu = nn.ReLU()
        if self.spec.aggregation == "multiscale_avg_max":
            self.feature_dim = sum(
                2 * self.spec.channels[layer_index] * bins
                for layer_index, bins in self.spec.taps
            )
        elif self.spec.aggregation == "final_fixed_mean":
            if self.spec.fixed_mean_bins <= 0:
                raise ValueError("final_fixed_mean requires fixed_mean_bins > 0")
            self.feature_dim = self.spec.channels[-1] * self.spec.fixed_mean_bins
        else:
            raise ValueError(f"unknown aggregation: {self.spec.aggregation}")
        self.head = nn.Linear(self.feature_dim, self.num_classes)

    @staticmethod
    def _pool_tap(x: torch.Tensor, bins: int) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, (1, bins)).flatten(1)
        maximum = F.adaptive_max_pool2d(x, (1, bins)).flatten(1)
        return torch.cat((avg, maximum), dim=1)

    def _aggregate(self, activations: list[torch.Tensor]) -> torch.Tensor:
        if self.spec.aggregation == "final_fixed_mean":
            return self._fixed_bin_mean(
                activations[-1],
                bins=self.spec.fixed_mean_bins,
            )
        return torch.cat(
            [self._pool_tap(activations[index], bins) for index, bins in self.spec.taps],
            dim=1,
        )

    @staticmethod
    def _fixed_bin_mean(x: torch.Tensor, *, bins: int) -> torch.Tensor:
        """Mean fixed contiguous bins with explicit integer boundaries.

        For the Dense-S/M/L contract this maps 31 time positions to boundaries
        ``0,4,...,28,31``.  Explicit boundaries make the deployment transform
        independent of framework-specific adaptive-pooling conventions.
        """

        length = int(x.shape[-1])
        if bins <= 0 or length < bins:
            raise ValueError(f"cannot split length {length} into {bins} fixed bins")
        base, remainder = divmod(length, bins)
        # Put the remainder into the earliest bins: 31 -> 4,4,...,4,3.
        widths = [base + int(index < remainder) for index in range(bins)]
        chunks: list[torch.Tensor] = []
        start = 0
        for width in widths:
            chunks.append(x[..., start : start + width].mean(dim=-1))
            start += width
        return torch.stack(chunks, dim=-1).flatten(1)

    def _post_conv(self, x: torch.Tensor, layer_index: int) -> torch.Tensor:
        if layer_index in self.spec.pool_after:
            x = F.max_pool2d(x, kernel_size=(1, 2), stride=(1, 2))
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)
        x = self._temporal_unshuffle(x)
        activations: list[torch.Tensor] = []
        for index in range(1, self.num_conv_layers + 1):
            x = self.relu(getattr(self, f"bn{index}")(getattr(self, f"conv{index}")(x)))
            x = self._post_conv(x, index - 1)
            activations.append(x)
        return self._aggregate(activations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))

    @torch.no_grad()
    def forward_ltsim(self, x: torch.Tensor, runner: LTSimMVMRunner) -> torch.Tensor:
        self._validate_input(x)
        x = self._temporal_unshuffle(x)
        activations: list[torch.Tensor] = []
        for index in range(1, self.num_conv_layers + 1):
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
            x = self.relu(x)
            x = self._post_conv(x, index - 1)
            activations.append(x)
        features = self._aggregate(activations)
        return runner.linear(
            features,
            self.head.weight.detach().t().contiguous(),
            self.head.bias.detach(),
        )

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "input_contract": "one electrical ECG lead encoded as two non-negative rails",
            "input_shape": [self.input_channels, 1, self.input_samples],
            "sample_rate_hz": self.sample_rate_hz,
            "num_classes": self.num_classes,
            "channels": list(self.spec.channels),
            "kernels": list(self.spec.kernels),
            "strides": list(self.spec.strides),
            "dilations": list(self.spec.dilations),
            "temporal_unshuffle": self.spec.temporal_unshuffle,
            "pool_after_zero_based": list(self.spec.pool_after),
            "aggregation": self.spec.aggregation,
            "fixed_mean_bins": self.spec.fixed_mean_bins,
            "tied_signed_first_layer": self.spec.tied_signed_first_layer,
            "temporal_taps": [list(item) for item in self.spec.taps],
            "feature_dim": self.feature_dim,
            "electronic_ops": [
                "fixed ECG preprocessing and dual-rail encoding",
                "lossless temporal unshuffle",
                "relu",
                "adaptive avg/max pooling",
                "fixed contiguous-bin mean pooling",
                "concatenation",
                "argmax",
            ],
            "learned_linear_ops": "all routed through LTsim Conv/Linear MVM",
        }

    def _temporal_unshuffle(self, x: torch.Tensor) -> torch.Tensor:
        factor = self.spec.temporal_unshuffle
        if factor == 1:
            return x
        batch, channels, height, samples = x.shape
        if height != 1 or samples % factor:
            raise ValueError(
                f"temporal length {samples} is not divisible by unshuffle factor {factor}"
            )
        return (
            x.reshape(batch, channels, height, samples // factor, factor)
            .permute(0, 1, 4, 2, 3)
            .reshape(batch, channels * factor, height, samples // factor)
        )

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4 or tuple(x.shape[1:3]) != (self.input_channels, 1):
            raise ValueError(
                "RhythmTail expects [batch, 2, 1, samples] dual-rail input; "
                f"got {tuple(x.shape)}"
            )
        if x.shape[-1] != self.input_samples:
            raise ValueError(f"expected {self.input_samples} samples, got {x.shape[-1]}")
        if torch.any(x < -1e-6):
            raise ValueError("dual-rail LTsim input must be non-negative")


def build_rhythm_tail_model(
    variant: str = "rhythm_tail_13k",
    *,
    num_classes: int | None = None,
) -> RhythmTail:
    return RhythmTail(variant=variant, num_classes=num_classes)


def rhythm_tail_mvm_shapes(
    variant: str,
    *,
    num_classes: int | None = None,
    input_samples: int = 2500,
) -> tuple[RhythmMVMShape, ...]:
    spec = RHYTHM_TAIL_SPECS[_normalize_variant(variant)]
    resolved_num_classes = (
        spec.default_num_classes if num_classes is None else int(num_classes)
    )
    shapes: list[RhythmMVMShape] = []
    factor = spec.temporal_unshuffle
    if input_samples % factor:
        raise ValueError("input_samples must be divisible by temporal_unshuffle")
    length = int(input_samples) // factor
    in_channels = RhythmTail.input_channels * factor
    for layer_index, (out_channels, kernel, stride, dilation) in enumerate(zip(
        spec.channels,
        spec.kernels,
        spec.strides,
        spec.dilations,
    )):
        padding = dilation * (kernel - 1) // 2
        length = (length + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
        shapes.append(
            RhythmMVMShape(
                batch=1,
                rows=length,
                k_with_bias=in_channels * kernel + 1,
                outputs=out_channels,
            )
        )
        if layer_index in spec.pool_after:
            length = (length - 2) // 2 + 1
        in_channels = out_channels
    if spec.aggregation == "multiscale_avg_max":
        feature_dim = sum(2 * spec.channels[index] * bins for index, bins in spec.taps)
    elif spec.aggregation == "final_fixed_mean":
        feature_dim = spec.channels[-1] * spec.fixed_mean_bins
    else:
        raise ValueError(f"unknown aggregation: {spec.aggregation}")
    shapes.append(RhythmMVMShape(1, 1, feature_dim + 1, resolved_num_classes))
    return tuple(shapes)


def compute_rhythm_tail_resources(
    variant: str = "rhythm_tail_13k",
    *,
    num_classes: int | None = None,
) -> RhythmTailResourceReport:
    model = build_rhythm_tail_model(variant, num_classes=num_classes)
    shapes = rhythm_tail_mvm_shapes(variant, num_classes=num_classes)
    macs = sum(
        shape.batch * shape.rows * (shape.k_with_bias - 1) * shape.outputs
        for shape in shapes
    )
    receptive_samples = _receptive_field_samples(model.spec)
    state_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in model.state_dict().values()
    )
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    return RhythmTailResourceReport(
        variant=model.variant,
        trainable_parameters=sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        trainable_optical_macs=int(macs),
        state_tensor_bytes=int(state_bytes),
        serialized_weights_bytes=int(buffer.tell()),
        learned_mvm_count=len(shapes),
        logical_mvm_vectors=sum(shape.batch * shape.rows for shape in shapes),
        feature_dim=model.feature_dim,
        receptive_field_samples=receptive_samples,
        receptive_field_seconds=receptive_samples / float(model.sample_rate_hz),
        mvm_shapes=shapes,
    )


def encode_dual_rail(
    signal_mv: torch.Tensor,
    *,
    clip_mv: float = 5.0,
) -> torch.Tensor:
    """Encode one signed lead as two non-negative LTsim input rails.

    ``signal_mv`` may be ``[L]`` or ``[B, L]``.  The result is ``[2,1,L]`` or
    ``[B,2,1,L]`` respectively.  A fixed clip is used so deployment does not
    depend on sample-specific amplitude scaling.
    """

    if clip_mv <= 0:
        raise ValueError("clip_mv must be positive")
    if signal_mv.ndim not in (1, 2):
        raise ValueError("signal_mv must have shape [L] or [B,L]")
    normalized = torch.clamp(signal_mv.to(torch.float32) / float(clip_mv), -1.0, 1.0)
    rails = torch.stack((normalized.clamp_min(0.0), (-normalized).clamp_min(0.0)), dim=-2)
    return rails.unsqueeze(-2)


def _normalize_variant(variant: str) -> str:
    normalized = variant.strip().lower().replace("-", "_")
    if normalized not in RHYTHM_TAIL_SPECS:
        raise ValueError(f"unknown RhythmTail variant: {variant!r}")
    return normalized


def _receptive_field_samples(spec: RhythmTailSpec) -> int:
    receptive = spec.temporal_unshuffle
    jump = spec.temporal_unshuffle
    for index, (kernel, stride, dilation) in enumerate(
        zip(spec.kernels, spec.strides, spec.dilations)
    ):
        receptive += (kernel - 1) * dilation * jump
        jump *= stride
        if index in spec.pool_after:
            receptive += jump
            jump *= 2
    return int(receptive)
