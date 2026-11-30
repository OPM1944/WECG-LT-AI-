"""Exact-forward, straight-through QAT over the Gazelle digital twin."""

from __future__ import annotations

from functools import reduce
from operator import mul
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

from .gazelle_twin import TorchGazelleTwin
from .patch_pyramid import PatchPyramid53K, PyramidTailR32, _PatchPyramidBase
from .qat import fold_conv_bn_differentiable
from .rhythm_tail import RhythmTail


class _ExactForwardSurrogateBackward(torch.autograd.Function):
    """Return the exact tensor while routing gradients through a surrogate."""

    @staticmethod
    def forward(
        ctx: object,
        exact: Tensor,
        surrogate: Tensor,
    ) -> Tensor:
        del ctx
        if exact.shape != surrogate.shape:
            raise ValueError("exact and surrogate tensors must have equal shapes")
        if exact.device != surrogate.device:
            raise ValueError("exact and surrogate tensors must share a device")
        return exact

    @staticmethod
    def backward(ctx: object, grad_output: Tensor) -> tuple[None, Tensor]:
        del ctx
        return None, grad_output


def exact_forward_surrogate_backward(exact: Tensor, surrogate: Tensor) -> Tensor:
    """Expose exact forward values with identity STE gradients to surrogate."""

    return _ExactForwardSurrogateBackward.apply(exact, surrogate)


def _quantize_activation_ste(
    x: Tensor,
    *,
    scale: float,
    bits: int,
) -> tuple[Tensor, Tensor]:
    if scale <= 0.0:
        raise ValueError("activation scale must be positive")
    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported input bits: {bits}")
    if torch.any(x.detach() < -1e-6):
        raise ValueError("unsigned Gazelle activation received negative values")
    qmax = (1 << bits) - 1
    scale_tensor = torch.as_tensor(scale, dtype=x.dtype, device=x.device)
    codes = torch.clamp(
        torch.round(x.detach() / scale_tensor), 0, qmax
    ).to(torch.int32)
    dequantized = codes.to(dtype=x.dtype) * scale_tensor
    return x + (dequantized - x).detach(), codes


def _quantize_weight_bias_ste(
    weight_in_out: Tensor,
    bias: Tensor,
    *,
    bits: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported weight bits: {bits}")
    if weight_in_out.ndim != 2 or bias.ndim != 1:
        raise ValueError("weight must be [K,N] and bias must be [N]")
    if weight_in_out.shape[1] != bias.numel():
        raise ValueError("weight output dimension and bias length differ")
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    matrix = torch.cat([weight_in_out, bias.reshape(1, -1)], dim=0)
    scale = matrix.detach().abs().amax(dim=0).clamp_min(1e-6) / float(qmax)
    codes = torch.clamp(
        torch.round(matrix.detach() / scale.reshape(1, -1)), qmin, qmax
    ).to(torch.int32)
    dequantized = codes.to(dtype=matrix.dtype) * scale.reshape(1, -1)
    matrix_ste = matrix + (dequantized - matrix).detach()
    return matrix_ste[:-1], matrix_ste[-1], codes[:-1], codes[-1], scale


@torch.no_grad()
def _exact_decoded_mvm(
    input_codes: Tensor,
    weight_codes: Tensor,
    bias_codes: Tensor,
    weight_scale: Tensor,
    *,
    activation_scale: float,
    input_bits: int,
    twin: TorchGazelleTwin,
    strict_qat_bias_correction: bool,
    bias_split: bool,
) -> Tensor:
    if input_codes.ndim < 2:
        raise ValueError("input codes must include batch and feature dimensions")
    batch = int(input_codes.shape[0])
    rows = reduce(mul, (int(value) for value in input_codes.shape[1:-1]), 1)
    feature_dim = int(input_codes.shape[-1])
    input_3d = input_codes.reshape(batch, rows, feature_dim)
    qmax = (1 << input_bits) - 1
    one_code = int(round(1.0 / float(activation_scale)))
    one_code = min(max(one_code, 0), qmax)
    if bias_split:
        # Keep [W;b] joint quantization above, but execute only W optically.
        # This exactly mirrors CompiledPyramidTailBiasSplitLTSim and avoids
        # crossing the next physical K=8 tile solely for a constant-one row.
        output_codes = twin.mvm_codes(
            input_3d,
            weight_codes.unsqueeze(0),
            input_bits=input_bits,
        )
    else:
        augmented_input = torch.cat(
            [
                input_3d,
                torch.full(
                    (batch, rows, 1),
                    one_code,
                    dtype=torch.int32,
                    device=input_codes.device,
                ),
            ],
            dim=-1,
        )
        augmented_weight = torch.cat(
            [weight_codes, bias_codes.reshape(1, -1)], dim=0
        ).unsqueeze(0)
        output_codes = twin.mvm_codes(
            augmented_input,
            augmented_weight,
            input_bits=input_bits,
        )
    decoded_scale = weight_scale.to(
        device=input_codes.device, dtype=torch.float32
    ) * float(activation_scale)
    decoded = output_codes.to(torch.float32) * decoded_scale.reshape(1, 1, -1)
    if bias_split:
        represented_one = (
            1.0
            if strict_qat_bias_correction
            else float(one_code) * float(activation_scale)
        )
        decoded = decoded + (
            bias_codes.to(torch.float32)
            * weight_scale.to(device=input_codes.device, dtype=torch.float32)
            * represented_one
        ).reshape(1, 1, -1)
    elif strict_qat_bias_correction:
        represented_one = float(one_code) * float(activation_scale)
        correction = (
            bias_codes.to(torch.float32)
            * (1.0 - represented_one)
            * weight_scale.to(device=input_codes.device, dtype=torch.float32)
        )
        decoded = decoded + correction.reshape(1, 1, -1)
    return decoded.reshape(*input_codes.shape[:-1], weight_codes.shape[1])


def gazelle_linear_ste(
    x: Tensor,
    weight_in_out: Tensor,
    bias: Tensor,
    *,
    activation_scale: float,
    input_bits: int,
    twin: TorchGazelleTwin,
    strict_qat_bias_correction: bool = True,
    bias_split: bool = False,
) -> Tensor:
    """Linear layer with exact Gazelle forward and ideal-quantized STE backward."""

    x_ste, input_codes = _quantize_activation_ste(
        x, scale=activation_scale, bits=input_bits
    )
    weight_ste, bias_ste, weight_codes, bias_codes, weight_scale = (
        _quantize_weight_bias_ste(weight_in_out, bias, bits=input_bits)
    )
    surrogate = F.linear(x_ste, weight_ste.t().contiguous(), bias_ste)
    exact = _exact_decoded_mvm(
        input_codes,
        weight_codes,
        bias_codes,
        weight_scale,
        activation_scale=activation_scale,
        input_bits=input_bits,
        twin=twin,
        strict_qat_bias_correction=strict_qat_bias_correction,
        bias_split=bias_split,
    ).to(dtype=surrogate.dtype)
    return exact_forward_surrogate_backward(exact, surrogate)


def gazelle_conv2d_ste(
    x: Tensor,
    weight_oihw: Tensor,
    bias: Tensor,
    stride: int | tuple[int, int],
    padding: int | tuple[int, int],
    dilation: int | tuple[int, int],
    *,
    activation_scale: float,
    input_bits: int,
    twin: TorchGazelleTwin,
    strict_qat_bias_correction: bool = True,
    bias_split: bool = False,
) -> Tensor:
    """Convolution with exact im2col Gazelle forward and quantized STE backward."""

    x_ste, input_codes = _quantize_activation_ste(
        x, scale=activation_scale, bits=input_bits
    )
    out_channels = int(weight_oihw.shape[0])
    weight_in_out = weight_oihw.reshape(out_channels, -1).t().contiguous()
    weight_ste, bias_ste, weight_codes, bias_codes, weight_scale = (
        _quantize_weight_bias_ste(weight_in_out, bias, bits=input_bits)
    )
    weight_ste_oihw = weight_ste.t().reshape_as(weight_oihw).contiguous()
    surrogate = F.conv2d(
        x_ste,
        weight_ste_oihw,
        bias_ste,
        stride=stride,
        padding=padding,
        dilation=dilation,
    )

    patches = F.unfold(
        input_codes.to(torch.float32),
        kernel_size=weight_oihw.shape[-2:],
        dilation=dilation,
        padding=padding,
        stride=stride,
    ).transpose(1, 2).to(torch.int32)
    exact_rows = _exact_decoded_mvm(
        patches,
        weight_codes,
        bias_codes,
        weight_scale,
        activation_scale=activation_scale,
        input_bits=input_bits,
        twin=twin,
        strict_qat_bias_correction=strict_qat_bias_correction,
        bias_split=bias_split,
    )
    exact = exact_rows.transpose(1, 2).reshape_as(surrogate).to(
        dtype=surrogate.dtype
    )
    return exact_forward_surrogate_backward(exact, surrogate)


def _strict_twin_conv(
    model: _PatchPyramidBase,
    x: Tensor,
    index: int,
    *,
    scales: Mapping[str, float],
    input_bits: int,
    twin: TorchGazelleTwin,
    strict_qat_bias_correction: bool,
    bias_split: bool,
) -> Tensor:
    weight, bias, stride, padding, dilation = fold_conv_bn_differentiable(
        model, index
    )
    value = gazelle_conv2d_ste(
        x,
        weight,
        bias,
        stride,
        padding,
        dilation,
        activation_scale=scales[f"conv{index}"],
        input_bits=input_bits,
        twin=twin,
        strict_qat_bias_correction=strict_qat_bias_correction,
        bias_split=bias_split,
    )
    return model.relu(value)


def forward_patch_pyramid_gazelle_twin_qat(
    model: _PatchPyramidBase,
    x: Tensor,
    *,
    activation_scales: Mapping[str, float],
    input_bits: int,
    twin: TorchGazelleTwin,
    strict_qat_bias_correction: bool = True,
    bias_split: bool = False,
) -> Tensor:
    """Run every PyramidTail/PatchPyramid MVM through exact-forward STE."""

    scales = {str(name): float(value) for name, value in activation_scales.items()}
    required = {
        *(f"conv{index}" for index in range(1, model.num_conv_layers + 1)),
        "head",
    }
    missing = sorted(required.difference(scales))
    if missing:
        raise ValueError(f"missing fixed activation scales: {missing}")

    def conv(value: Tensor, index: int) -> Tensor:
        return _strict_twin_conv(
            model,
            value,
            index,
            scales=scales,
            input_bits=input_bits,
            twin=twin,
            strict_qat_bias_correction=strict_qat_bias_correction,
            bias_split=bias_split,
        )

    if isinstance(model, PyramidTailR32):
        for index in range(1, 5):
            x = conv(x, index)
        h4 = x
        h5 = conv(h4, 5)
        features = model._aggregate(h4, h5)
    elif isinstance(model, PatchPyramid53K):
        x = conv(model._space_to_depth(x), 1)
        x = conv(model._space_to_depth(x), 2)
        x = conv(model._space_to_depth(x), 3)
        x = conv(x, 4)
        h8 = conv(x, 5)
        h4 = conv(model._space_to_depth(h8), 6)
        features = model._aggregate(h8, h4)
    else:
        raise TypeError(
            f"unsupported patch-pyramid model type: {type(model).__name__}"
        )

    return gazelle_linear_ste(
        features,
        model.head.weight.t().contiguous(),
        model.head.bias,
        activation_scale=scales["head"],
        input_bits=input_bits,
        twin=twin,
        strict_qat_bias_correction=strict_qat_bias_correction,
        bias_split=bias_split,
    )


def forward_rhythm_tail_gazelle_twin_qat(
    model: RhythmTail,
    x: Tensor,
    *,
    activation_scales: Mapping[str, float],
    input_bits: int,
    twin: TorchGazelleTwin,
    strict_qat_bias_correction: bool = True,
    bias_split: bool = False,
    head_replicas: int = 1,
) -> Tensor:
    """Run every RhythmTail Conv/Linear through exact-forward Gazelle STE.

    Temporal pooling and feature concatenation remain the same fixed electronic
    operations used by the deployment graph.  The function therefore changes
    only the learned MVM boundary: its forward path follows the recovered
    Gazelle LUT/ADC/rounding/noise chain, while gradients use the quantized
    dense surrogate.
    """

    scales = {str(name): float(value) for name, value in activation_scales.items()}
    required = {
        *(f"conv{index}" for index in range(1, model.num_conv_layers + 1)),
        "head",
    }
    missing = sorted(required.difference(scales))
    if missing:
        raise ValueError(f"missing fixed activation scales: {missing}")

    model._validate_input(x)
    x = model._temporal_unshuffle(x)
    activations: list[Tensor] = []
    for index in range(1, model.num_conv_layers + 1):
        weight, bias, stride, padding, dilation = fold_conv_bn_differentiable(
            model, index
        )
        x = gazelle_conv2d_ste(
            x,
            weight,
            bias,
            stride,
            padding,
            dilation,
            activation_scale=scales[f"conv{index}"],
            input_bits=input_bits,
            twin=twin,
            strict_qat_bias_correction=strict_qat_bias_correction,
            bias_split=bias_split,
        )
        x = model.relu(x)
        x = model._post_conv(x, index - 1)
        activations.append(x)

    features = model._aggregate(activations)
    if head_replicas <= 0:
        raise ValueError("head_replicas must be positive")
    head_weight = model.head.weight.t().contiguous()
    head_bias = model.head.bias
    if head_replicas > 1:
        head_weight = head_weight.repeat(1, head_replicas)
        head_bias = head_bias.repeat(head_replicas)
    logits = gazelle_linear_ste(
        features,
        head_weight,
        head_bias,
        activation_scale=scales["head"],
        input_bits=input_bits,
        twin=twin,
        strict_qat_bias_correction=strict_qat_bias_correction,
        bias_split=bias_split,
    )
    if head_replicas > 1:
        logits = logits.reshape(
            *logits.shape[:-1], head_replicas, model.head.out_features
        ).mean(dim=-2)
    return logits
