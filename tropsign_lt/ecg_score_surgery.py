"""Nested score-aware surgery for the selected ECG RhythmTail model.

The helpers in this module deliberately separate two questions:

* representation: append a narrow long-range graph residual without changing
  the already selected local/mid-range function;
* selection: retain the residual only when measured accuracy repays its
  licensed Gazelle latency cost.

The base function is embedded exactly in every blade candidate.  This makes
the architecture search monotone at the project level: the selected model is
always the better of the frozen base and a measured candidate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any

import torch

from .competition_scoring import break_even_accuracy, competition_score
from .rhythm_tail import RhythmTail


BASE_VARIANT = "rhythm_tail_10k"
BLADE_VARIANTS = (
    "rhythm_blade2",
    "rhythm_blade4",
    "rhythm_blade8",
    "rhythm_blade12",
)
BACKBONE_BLADE_VARIANTS = (
    "rhythm_blade2_c2_14",
    "rhythm_blade2_c3_14",
    "rhythm_blade2_c4_22",
    "rhythm_blade2_c5_22",
)


@dataclass(frozen=True)
class BladeScoreGate:
    """Frozen score gate for one measured architecture candidate."""

    variant: str
    latency_s: float
    break_even_accuracy: float
    break_even_correct: int
    additional_correct_required: int
    baseline_score: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_blade_topology(base: RhythmTail, candidate: RhythmTail) -> int:
    """Validate that ``candidate`` contains ``base`` as a feature prefix.

    Returns the exact number of inherited feature coordinates.
    """

    if base.variant != BASE_VARIANT:
        raise ValueError(f"base must be {BASE_VARIANT}, got {base.variant}")
    if candidate.variant not in BLADE_VARIANTS:
        raise ValueError(f"not a blade candidate: {candidate.variant}")
    if candidate.num_classes != base.num_classes:
        raise ValueError("base and candidate output dimensions differ")
    inherited_layers = base.num_conv_layers
    for field in ("channels", "kernels", "strides", "dilations"):
        base_values = getattr(base.spec, field)
        candidate_values = getattr(candidate.spec, field)
        if tuple(candidate_values[:inherited_layers]) != tuple(base_values):
            raise ValueError(f"candidate does not preserve base {field}")
    if tuple(candidate.spec.taps[: len(base.spec.taps)]) != tuple(base.spec.taps):
        raise ValueError("candidate does not preserve base feature taps as a prefix")
    if candidate.feature_dim <= base.feature_dim:
        raise ValueError("blade candidate must append residual features")
    return int(base.feature_dim)


def blade_residual_layout(model: RhythmTail) -> tuple[int, int, int]:
    """Return ``(prefix, channels, bins)`` for a nested blade readout.

    The final blade tap is laid out by :meth:`RhythmTail._pool_tap` as all
    channel-major average bins followed by all channel-major maximum bins.
    Keeping this indexing in one audited helper avoids treating pooled feature
    coordinates as if they were independent neurons during channel surgery.
    """

    if model.variant not in (*BLADE_VARIANTS, *BACKBONE_BLADE_VARIANTS):
        raise ValueError(f"not a blade candidate: {model.variant}")
    layer_index, bins = model.spec.taps[-1]
    if layer_index != model.num_conv_layers - 1:
        raise ValueError("blade residual must be the final convolution tap")
    channels = int(model.spec.channels[-1])
    residual_features = 2 * channels * int(bins)
    prefix = int(model.feature_dim) - residual_features
    if prefix <= 0:
        raise ValueError("invalid blade residual feature layout")
    return prefix, channels, int(bins)


def blade_channel_feature_indices(
    model: RhythmTail,
    channels: list[int] | tuple[int, ...],
) -> tuple[int, ...]:
    """Map logical residual channels to their avg/max head coordinates."""

    prefix, width, bins = blade_residual_layout(model)
    selected = tuple(int(channel) for channel in channels)
    if len(set(selected)) != len(selected):
        raise ValueError("blade channels must be unique")
    if any(channel < 0 or channel >= width for channel in selected):
        raise ValueError(f"blade channel outside [0,{width}): {selected}")
    average = [
        prefix + channel * bins + offset
        for channel in selected
        for offset in range(bins)
    ]
    maximum_start = prefix + width * bins
    maximum = [
        maximum_start + channel * bins + offset
        for channel in selected
        for offset in range(bins)
    ]
    return tuple((*average, *maximum))


@torch.no_grad()
def compress_blade_channels(
    source: RhythmTail,
    target: RhythmTail,
    selected_channels: list[int] | tuple[int, ...],
) -> tuple[int, ...]:
    """Structurally compress a trained blade into a narrower nested blade.

    This is an exact channel restriction, not a low-rank factorization.  The
    frozen base graph is copied unchanged; selected final-convolution states,
    BN statistics and their complete avg/max readout blocks are retained.
    No electronic gather is needed after export because the target owns an
    ordinary dense Conv and Linear of the smaller physical shape.
    """

    source_prefix, source_width, source_bins = blade_residual_layout(source)
    target_prefix, target_width, target_bins = blade_residual_layout(target)
    selected = tuple(int(channel) for channel in selected_channels)
    if source_prefix != target_prefix:
        raise ValueError("source and target do not share the same base feature prefix")
    if source_bins != target_bins:
        raise ValueError("source and target blade bins differ")
    if len(selected) != target_width:
        raise ValueError(
            f"target width {target_width} requires {target_width} channels, got {len(selected)}"
        )
    if source_width <= target_width:
        raise ValueError("target blade must be narrower than source blade")
    # Reuse the shared validation for the inherited graph contract.
    base = RhythmTail(variant=BASE_VARIANT, num_classes=source.num_classes)
    validate_blade_topology(base, source)
    validate_blade_topology(base, target)
    if len(set(selected)) != len(selected):
        raise ValueError("selected channels must be unique")
    if any(channel < 0 or channel >= source_width for channel in selected):
        raise ValueError(f"source channel outside [0,{source_width}): {selected}")

    inherited_layers = source.num_conv_layers - 1
    for index in range(1, inherited_layers + 1):
        getattr(target, f"conv{index}").load_state_dict(
            getattr(source, f"conv{index}").state_dict(), strict=True
        )
        getattr(target, f"bn{index}").load_state_dict(
            getattr(source, f"bn{index}").state_dict(), strict=True
        )

    source_conv = getattr(source, f"conv{source.num_conv_layers}")
    target_conv = getattr(target, f"conv{target.num_conv_layers}")
    index = torch.as_tensor(selected, dtype=torch.long, device=source_conv.weight.device)
    target_conv.weight.copy_(source_conv.weight.index_select(0, index))
    if source_conv.bias is None or target_conv.bias is None:
        if source_conv.bias is not None or target_conv.bias is not None:
            raise ValueError("source and target convolution bias contracts differ")
    else:
        target_conv.bias.copy_(source_conv.bias.index_select(0, index))

    source_bn = getattr(source, f"bn{source.num_conv_layers}")
    target_bn = getattr(target, f"bn{target.num_conv_layers}")
    for name in ("weight", "bias", "running_mean", "running_var"):
        getattr(target_bn, name).copy_(getattr(source_bn, name).index_select(0, index))
    target_bn.num_batches_tracked.copy_(source_bn.num_batches_tracked)

    target.head.weight.zero_()
    target.head.weight[:, :target_prefix].copy_(source.head.weight[:, :source_prefix])
    source_columns = blade_channel_feature_indices(source, selected)
    target_columns = blade_channel_feature_indices(target, tuple(range(target_width)))
    source_column_index = torch.as_tensor(
        source_columns, dtype=torch.long, device=source.head.weight.device
    )
    target_column_index = torch.as_tensor(
        target_columns, dtype=torch.long, device=target.head.weight.device
    )
    # Advanced indexing returns a copy, so assignment (rather than ``copy_``
    # on the indexed result) is required to mutate the target parameter.
    target.head.weight[:, target_column_index] = source.head.weight.index_select(
        1, source_column_index
    )
    target.head.bias.copy_(source.head.bias)
    return selected


@torch.no_grad()
def compress_rhythm_backbone_channels(
    source: RhythmTail,
    target: RhythmTail,
    selections: Mapping[int, list[int] | tuple[int, ...]],
) -> dict[int, tuple[int, ...]]:
    """Materialize an internal-channel restriction as a smaller dense graph.

    ``selections`` uses one-based Conv layer indices.  Every selected output
    channel is copied together with its BN state, and the identical index set
    is applied to the next Conv input.  For tapped layers, complete avg/max bin
    blocks are remapped into the smaller head.  The result contains no runtime
    mask, gather, sparse kernel or additional MVM.
    """

    if source.num_conv_layers != target.num_conv_layers:
        raise ValueError("source and target convolution depths differ")
    if source.num_classes != target.num_classes:
        raise ValueError("source and target class counts differ")
    for field in ("kernels", "strides", "dilations", "taps", "pool_after"):
        if tuple(getattr(source.spec, field)) != tuple(getattr(target.spec, field)):
            raise ValueError(f"source and target {field} contracts differ")
    if source.spec.aggregation != target.spec.aggregation:
        raise ValueError("source and target aggregation contracts differ")
    if source.spec.temporal_unshuffle != target.spec.temporal_unshuffle:
        raise ValueError("source and target temporal unshuffle contracts differ")

    unknown = sorted(set(int(index) for index in selections).difference(
        range(1, source.num_conv_layers + 1)
    ))
    if unknown:
        raise ValueError(f"unknown Conv selections: {unknown}")
    resolved: dict[int, tuple[int, ...]] = {}
    for layer in range(1, source.num_conv_layers + 1):
        source_width = int(source.spec.channels[layer - 1])
        target_width = int(target.spec.channels[layer - 1])
        selected = tuple(
            int(channel)
            for channel in selections.get(layer, tuple(range(source_width)))
        )
        if len(selected) != target_width:
            raise ValueError(
                f"Conv{layer} target width {target_width} requires that many "
                f"source channels, got {len(selected)}"
            )
        if len(set(selected)) != len(selected):
            raise ValueError(f"Conv{layer} selection contains duplicates")
        if any(channel < 0 or channel >= source_width for channel in selected):
            raise ValueError(
                f"Conv{layer} source channel outside [0,{source_width}): {selected}"
            )
        resolved[layer] = selected

    for layer in range(1, source.num_conv_layers + 1):
        source_conv = getattr(source, f"conv{layer}")
        target_conv = getattr(target, f"conv{layer}")
        if not hasattr(source_conv, "weight") or not hasattr(target_conv, "weight"):
            raise TypeError("backbone restriction currently requires ordinary Conv weights")
        output_index = torch.as_tensor(
            resolved[layer], dtype=torch.long, device=source_conv.weight.device
        )
        if layer == 1:
            input_index = torch.arange(
                source_conv.weight.shape[1],
                dtype=torch.long,
                device=source_conv.weight.device,
            )
        else:
            input_index = torch.as_tensor(
                resolved[layer - 1],
                dtype=torch.long,
                device=source_conv.weight.device,
            )
        weight = source_conv.weight.index_select(0, output_index).index_select(
            1, input_index
        )
        if tuple(weight.shape) != tuple(target_conv.weight.shape):
            raise ValueError(
                f"Conv{layer} restricted weight {tuple(weight.shape)} does not match "
                f"target {tuple(target_conv.weight.shape)}"
            )
        target_conv.weight.copy_(weight)
        if source_conv.bias is None or target_conv.bias is None:
            if source_conv.bias is not None or target_conv.bias is not None:
                raise ValueError(f"Conv{layer} bias contracts differ")
        else:
            target_conv.bias.copy_(source_conv.bias.index_select(0, output_index))

        source_bn = getattr(source, f"bn{layer}")
        target_bn = getattr(target, f"bn{layer}")
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(target_bn, name).copy_(
                getattr(source_bn, name).index_select(0, output_index)
            )
        target_bn.num_batches_tracked.copy_(source_bn.num_batches_tracked)

    source_columns: list[int] = []
    target_columns: list[int] = []
    source_offset = 0
    target_offset = 0
    for layer_index, bins in source.spec.taps:
        layer = int(layer_index) + 1
        source_width = int(source.spec.channels[layer_index])
        target_width = int(target.spec.channels[layer_index])
        selected = resolved[layer]
        source_columns.extend(
            source_offset + channel * bins + offset
            for channel in selected
            for offset in range(bins)
        )
        source_maximum = source_offset + source_width * bins
        source_columns.extend(
            source_maximum + channel * bins + offset
            for channel in selected
            for offset in range(bins)
        )
        target_columns.extend(
            target_offset + channel * bins + offset
            for channel in range(target_width)
            for offset in range(bins)
        )
        target_maximum = target_offset + target_width * bins
        target_columns.extend(
            target_maximum + channel * bins + offset
            for channel in range(target_width)
            for offset in range(bins)
        )
        source_offset += 2 * source_width * bins
        target_offset += 2 * target_width * bins
    if source_offset != source.feature_dim or target_offset != target.feature_dim:
        raise ValueError("head tap layout does not cover the complete feature vector")
    source_column_index = torch.as_tensor(
        source_columns, dtype=torch.long, device=source.head.weight.device
    )
    target_column_index = torch.as_tensor(
        target_columns, dtype=torch.long, device=target.head.weight.device
    )
    target.head.weight.zero_()
    target.head.weight[:, target_column_index] = source.head.weight.index_select(
        1, source_column_index
    )
    target.head.bias.copy_(source.head.bias)
    return resolved


@torch.no_grad()
def transplant_base_into_blade(base: RhythmTail, candidate: RhythmTail) -> int:
    """Embed the frozen base function in a wider long-context candidate.

    Conv/BN blocks inherited from the base are copied bit-for-bit.  Existing
    head columns and bias are copied, while every newly appended head column is
    zeroed.  Consequently the new graph branch has exactly zero contribution
    before training.
    """

    inherited_features = validate_blade_topology(base, candidate)
    for index in range(1, base.num_conv_layers + 1):
        getattr(candidate, f"conv{index}").load_state_dict(
            getattr(base, f"conv{index}").state_dict(), strict=True
        )
        getattr(candidate, f"bn{index}").load_state_dict(
            getattr(base, f"bn{index}").state_dict(), strict=True
        )
    candidate.head.weight.zero_()
    candidate.head.weight[:, :inherited_features].copy_(base.head.weight)
    candidate.head.bias.copy_(base.head.bias)
    return inherited_features


def merge_nested_activation_scales(
    base: RhythmTail,
    candidate: RhythmTail,
    *,
    base_scales: Mapping[str, float],
    candidate_scales: Mapping[str, float],
) -> dict[str, float]:
    """Preserve every inherited strict scale and add only new-layer scales.

    Keeping the base head scale is important: at zero residual, the first 320
    feature coordinates must be quantized under the same contract as the
    selected strict-uint4 model.
    """

    validate_blade_topology(base, candidate)
    required_base = {*(f"conv{i}" for i in range(1, base.num_conv_layers + 1)), "head"}
    missing_base = sorted(required_base.difference(base_scales))
    if missing_base:
        raise ValueError(f"base scales are missing {missing_base}")
    merged = {name: float(base_scales[name]) for name in required_base}
    for index in range(base.num_conv_layers + 1, candidate.num_conv_layers + 1):
        name = f"conv{index}"
        if name not in candidate_scales:
            raise ValueError(f"candidate scales are missing {name}")
        merged[name] = float(candidate_scales[name])
    return merged


@torch.no_grad()
def project_last_kernel_to_zero_temporal_sum(candidate: RhythmTail) -> None:
    """Remove the constant graph mode from the appended long-range filters.

    For the final kernel ``W[..., q]`` this applies
    ``W_q <- W_q - mean_q(W_q)``.  The deployed operator remains one ordinary
    dense LTsim convolution; no runtime branch or electronic matrix is added.
    """

    if candidate.variant not in BLADE_VARIANTS:
        raise ValueError(f"not a blade candidate: {candidate.variant}")
    conv = getattr(candidate, f"conv{candidate.num_conv_layers}")
    conv.weight.sub_(conv.weight.mean(dim=-1, keepdim=True))


def residual_gradient_mask(candidate: RhythmTail, inherited_features: int):
    """Mask gradients so the inherited classifier columns stay immutable.

    The optimizer group containing ``candidate.head.weight`` must use zero
    weight decay; AdamW would otherwise move masked columns despite zero
    gradients.
    """

    if inherited_features <= 0 or inherited_features >= candidate.feature_dim:
        raise ValueError("invalid inherited feature prefix")
    mask = torch.zeros_like(candidate.head.weight)
    mask[:, inherited_features:] = 1
    return candidate.head.weight.register_hook(lambda gradient: gradient * mask)


def freeze_inherited_blade_parameters(
    base: RhythmTail,
    candidate: RhythmTail,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], int]:
    """Freeze the base subgraph and return residual optimizer groups.

    Returns ``(graph_parameters, residual_head_parameters, inherited_dim)``.
    The second group must be optimized with ``weight_decay=0``.
    """

    inherited_features = validate_blade_topology(base, candidate)
    for parameter in candidate.parameters():
        parameter.requires_grad_(False)
    last = candidate.num_conv_layers
    graph_parameters: list[torch.nn.Parameter] = []
    for module in (getattr(candidate, f"conv{last}"), getattr(candidate, f"bn{last}")):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
            graph_parameters.append(parameter)
    candidate.head.weight.requires_grad_(True)
    # The inherited bias already belongs to the selected base function.
    candidate.head.bias.requires_grad_(False)
    return graph_parameters, [candidate.head.weight], inherited_features


def build_blade_score_gate(
    *,
    variant: str,
    candidate_latency_s: float,
    baseline_accuracy: float,
    baseline_latency_s: float,
    validation_samples: int,
    optical_ratio: float = 1.0,
) -> BladeScoreGate:
    """Convert measured latency into an integer validation-error budget."""

    if validation_samples <= 0:
        raise ValueError("validation_samples must be positive")
    baseline = competition_score(optical_ratio, baseline_accuracy, baseline_latency_s)
    required = break_even_accuracy(
        target_total=baseline.total,
        optical_ratio=optical_ratio,
        latency_s=candidate_latency_s,
    )
    baseline_correct = round(float(baseline_accuracy) * validation_samples)
    # Ceiling with a small tolerance protects exact-integer floating values.
    required_correct = int(math.ceil(required * validation_samples - 1e-12))
    return BladeScoreGate(
        variant=variant,
        latency_s=float(candidate_latency_s),
        break_even_accuracy=float(required),
        break_even_correct=required_correct,
        additional_correct_required=max(required_correct - baseline_correct, 0),
        baseline_score=float(baseline.total),
    )
