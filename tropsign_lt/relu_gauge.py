"""Exact positive-channel ReLU gauge transforms for PyramidTail-r32.

The transform changes the parameter coordinates seen by quantization/LTsim but
preserves the ordinary eval-mode float function.  Learned gauge parameters are
folded into existing BatchNorm, Conv and Linear tensors before deployment, so
the exported graph has no additional operator, parameter or MVM.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .electric_noise import TorchLTSimNoiseConfig
from .patch_pyramid import PyramidTailR32
from .qat import fold_conv_bn_differentiable, quantized_conv2d_ste, quantized_linear_ste


TAIL_GAUGE_CHANNELS = (16, 24, 32, 48, 32)


class TailReLUGauge(nn.Module):
    """Positive per-channel scales parameterized in log space."""

    def __init__(self, *, max_abs_log_scale: float = 0.7) -> None:
        super().__init__()
        if max_abs_log_scale <= 0.0:
            raise ValueError("max_abs_log_scale must be positive")
        self.max_abs_log_scale = float(max_abs_log_scale)
        self.log_scales = nn.ParameterList(
            [nn.Parameter(torch.zeros(channels)) for channels in TAIL_GAUGE_CHANNELS]
        )

    def scales(self) -> tuple[Tensor, ...]:
        limit = self.max_abs_log_scale
        return tuple(torch.exp(values.clamp(-limit, limit)) for values in self.log_scales)

    def squared_log_penalty(self) -> Tensor:
        return torch.stack([values.square().mean() for values in self.log_scales]).mean()

    def summary(self) -> dict[str, object]:
        layers = []
        for index, values in enumerate(self.scales(), start=1):
            detached = values.detach().to(torch.float64).cpu()
            layers.append(
                {
                    "layer": index,
                    "channels": int(detached.numel()),
                    "minimum": float(detached.min().item()),
                    "maximum": float(detached.max().item()),
                    "mean": float(detached.mean().item()),
                    "std": float(detached.std(unbiased=False).item()),
                }
            )
        return {
            "max_abs_log_scale": self.max_abs_log_scale,
            "layers": layers,
        }


def _feature_scales(scales: tuple[Tensor, ...]) -> Tensor:
    d4, d5 = scales[3], scales[4]
    return torch.cat((d4.repeat_interleave(4), d5, d5), dim=0)


def _gauged_folded_conv(
    model: PyramidTailR32,
    index: int,
    scales: tuple[Tensor, ...],
) -> tuple[Tensor, Tensor, tuple[int, int], tuple[int, int], tuple[int, int]]:
    conv = getattr(model, f"conv{index}")
    bn = getattr(model, f"bn{index}")
    output_scale = scales[index - 1].to(
        device=conv.weight.device, dtype=conv.weight.dtype
    )
    # Preserve the same floating-point operation order used by
    # ``materialize_tail_relu_gauge`` followed by BN folding.  This matters at
    # exact quantizer half-steps even though the algebra is identical.
    transformed_weight = conv.weight
    if index > 1:
        input_scale = scales[index - 2].to(
            device=conv.weight.device, dtype=conv.weight.dtype
        )
        transformed_weight = transformed_weight / input_scale.reshape(1, -1, 1, 1)
    transformed_bn_weight = bn.weight * output_scale
    transformed_bn_bias = bn.bias * output_scale
    conv_bias = (
        conv.bias
        if conv.bias is not None
        else torch.zeros(
            conv.out_channels, dtype=conv.weight.dtype, device=conv.weight.device
        )
    )
    bn_scale = transformed_bn_weight / torch.sqrt(bn.running_var + bn.eps)
    weight = transformed_weight * bn_scale.reshape(-1, 1, 1, 1)
    bias = transformed_bn_bias + (conv_bias - bn.running_mean) * bn_scale
    return weight, bias, conv.stride, conv.padding, conv.dilation


def forward_tail_gauged_float(
    model: PyramidTailR32,
    x: Tensor,
    gauge: TailReLUGauge,
) -> Tensor:
    """Eval-mode folded float path used to verify exact gauge equivalence."""

    scales = gauge.scales()
    for index in range(1, 5):
        weight, bias, stride, padding, dilation = _gauged_folded_conv(
            model, index, scales
        )
        x = model.relu(
            F.conv2d(
                x,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )
    h4 = x
    weight, bias, stride, padding, dilation = _gauged_folded_conv(model, 5, scales)
    h5 = model.relu(
        F.conv2d(
            h4,
            weight,
            bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
        )
    )
    features = model._aggregate(h4, h5)
    feature_scale = _feature_scales(scales).to(
        device=model.head.weight.device, dtype=model.head.weight.dtype
    )
    return F.linear(features, model.head.weight / feature_scale, model.head.bias)


def forward_tail_gauged_strict_qat(
    model: PyramidTailR32,
    x: Tensor,
    gauge: TailReLUGauge,
    *,
    activation_scales: Mapping[str, float],
    input_bits: int,
    noise_config: TorchLTSimNoiseConfig | None = None,
    noise_training: bool = True,
) -> Tensor:
    """Strict folded/quantized path differentiable with respect to gauge scales."""

    required = {*(f"conv{i}" for i in range(1, 6)), "head"}
    missing = sorted(required.difference(activation_scales))
    if missing:
        raise ValueError(f"missing fixed activation scales: {missing}")
    scales = gauge.scales()
    for index in range(1, 5):
        weight, bias, stride, padding, dilation = _gauged_folded_conv(
            model, index, scales
        )
        x = quantized_conv2d_ste(
            x,
            weight,
            bias,
            stride,
            padding,
            dilation,
            input_bits=input_bits,
            fixed_activation_scale=float(activation_scales[f"conv{index}"]),
            noise_config=noise_config,
            noise_training=noise_training,
        )
        x = model.relu(x)
    h4 = x
    weight, bias, stride, padding, dilation = _gauged_folded_conv(model, 5, scales)
    h5 = quantized_conv2d_ste(
        h4,
        weight,
        bias,
        stride,
        padding,
        dilation,
        input_bits=input_bits,
        fixed_activation_scale=float(activation_scales["conv5"]),
        noise_config=noise_config,
        noise_training=noise_training,
    )
    h5 = model.relu(h5)
    features = model._aggregate(h4, h5)
    feature_scale = _feature_scales(scales).to(
        device=model.head.weight.device, dtype=model.head.weight.dtype
    )
    return quantized_linear_ste(
        features,
        model.head.weight / feature_scale,
        model.head.bias,
        input_bits=input_bits,
        fixed_activation_scale=float(activation_scales["head"]),
        noise_config=noise_config,
        noise_training=noise_training,
    )


@torch.no_grad()
def materialize_tail_relu_gauge(
    model: PyramidTailR32,
    gauge: TailReLUGauge,
) -> PyramidTailR32:
    """Fold a learned gauge into a copy of the ordinary deployment model."""

    exported = deepcopy(model).eval()
    scales = tuple(value.detach() for value in gauge.scales())
    for index, output_scale in enumerate(scales, start=1):
        bn = getattr(exported, f"bn{index}")
        cast = output_scale.to(device=bn.weight.device, dtype=bn.weight.dtype)
        bn.weight.mul_(cast)
        bn.bias.mul_(cast)
        if index < 5:
            next_conv = getattr(exported, f"conv{index + 1}")
            next_conv.weight.div_(
                cast.to(
                    device=next_conv.weight.device, dtype=next_conv.weight.dtype
                ).reshape(1, -1, 1, 1)
            )
    feature_scale = _feature_scales(scales).to(
        device=exported.head.weight.device, dtype=exported.head.weight.dtype
    )
    exported.head.weight.div_(feature_scale.reshape(1, -1))
    return exported
