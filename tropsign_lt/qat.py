from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F

from .electric_noise import (
    TorchLTSimNoiseConfig,
    TorchLTSimNoiseLike,
    add_decoded_ltsim_noise,
)
from .model import OpticalCNN, PooledOpticalCNN
from .tile_code_net import TileCodeNet, TileSoftmaxNet


def fake_quant_uint_ste(x: torch.Tensor, *, bits: int = 4, quantile: float | None = None) -> torch.Tensor:
    deq, _ = fake_quant_uint_ste_with_scale(x, bits=bits, quantile=quantile)
    return deq


def fake_quant_uint_ste_with_scale(
    x: torch.Tensor,
    *,
    bits: int = 4,
    quantile: float | None = None,
    fixed_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.any(x < -1e-6):
        raise ValueError("unsigned activation proxy received negative activation")
    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported activation bits: {bits}")
    if fixed_scale is not None:
        if fixed_scale <= 0.0:
            raise ValueError("fixed_scale must be positive")
        scale = torch.as_tensor(float(fixed_scale), dtype=x.dtype, device=x.device)
    elif quantile is not None and 0.0 < quantile < 1.0:
        max_value = torch.quantile(x.detach().reshape(-1).to(torch.float32), quantile).to(x.device).clamp_min(1e-6)
        max_value = torch.maximum(max_value, torch.ones((), dtype=max_value.dtype, device=max_value.device))
        qmax = (1 << bits) - 1
        scale = max_value / float(qmax)
    else:
        max_value = x.detach().amax().clamp_min(1e-6)
        max_value = torch.maximum(max_value, torch.ones((), dtype=max_value.dtype, device=max_value.device))
        qmax = (1 << bits) - 1
        scale = max_value / float(qmax)
    qmax = (1 << bits) - 1
    q = torch.clamp(torch.round(x / scale), 0, qmax)
    deq = q * scale
    return x + (deq - x).detach(), scale


def fake_quant_uint4_ste(x: torch.Tensor, *, quantile: float | None = None) -> torch.Tensor:
    return fake_quant_uint_ste(x, bits=4, quantile=quantile)


def fake_quant_weight_bias_per_output_ste(
    weight_in_out: torch.Tensor,
    bias: torch.Tensor,
    *,
    bits: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    weight_q, bias_q, _ = fake_quant_weight_bias_per_output_ste_with_scale(weight_in_out, bias, bits=bits)
    return weight_q, bias_q


def fake_quant_weight_bias_per_output_ste_with_scale(
    weight_in_out: torch.Tensor,
    bias: torch.Tensor,
    *,
    bits: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported weight bits: {bits}")
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    matrix = torch.cat([weight_in_out, bias.reshape(1, -1)], dim=0)
    scale = matrix.detach().abs().amax(dim=0).clamp_min(1e-6) / float(qmax)
    q = torch.clamp(torch.round(matrix / scale.reshape(1, -1)), qmin, qmax)
    deq = q * scale.reshape(1, -1)
    matrix_q = matrix + (deq - matrix).detach()
    return matrix_q[:-1], matrix_q[-1], scale


def fold_conv_bn_differentiable(model: PooledOpticalCNN, index: int) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int], tuple[int, int], tuple[int, int]]:
    conv = getattr(model, f"conv{index}")
    bn = getattr(model, f"bn{index}")
    bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels, dtype=conv.weight.dtype, device=conv.weight.device)
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    folded_weight = conv.weight * scale.reshape(-1, 1, 1, 1)
    folded_bias = bn.bias + (bias - bn.running_mean) * scale
    return folded_weight, folded_bias, conv.stride, conv.padding, conv.dilation


def quantized_conv2d_ste(
    x: torch.Tensor,
    weight_oihw: torch.Tensor,
    bias: torch.Tensor,
    stride,
    padding,
    dilation,
    *,
    activation_quantile: float | None = None,
    input_bits: int = 4,
    noise_config: TorchLTSimNoiseLike | None = None,
    noise_training: bool = True,
    fixed_activation_scale: float | None = None,
) -> torch.Tensor:
    x_q, activation_scale = fake_quant_uint_ste_with_scale(
        x,
        bits=input_bits,
        quantile=activation_quantile,
        fixed_scale=fixed_activation_scale,
    )
    out_channels = weight_oihw.shape[0]
    weight_in_out = weight_oihw.reshape(out_channels, -1).t().contiguous()
    weight_q, bias_q, weight_scale = fake_quant_weight_bias_per_output_ste_with_scale(
        weight_in_out, bias, bits=input_bits
    )
    weight_q_oihw = weight_q.t().reshape_as(weight_oihw).contiguous()
    output = F.conv2d(x_q, weight_q_oihw, bias_q, stride=stride, padding=padding, dilation=dilation)
    return add_decoded_ltsim_noise(
        output,
        activation_scale,
        weight_scale,
        noise_config,
        training=noise_training,
    )


def quantized_linear_ste(
    x: torch.Tensor,
    weight_out_in: torch.Tensor,
    bias: torch.Tensor,
    *,
    activation_quantile: float | None = None,
    input_bits: int = 4,
    noise_config: TorchLTSimNoiseLike | None = None,
    noise_training: bool = True,
    fixed_activation_scale: float | None = None,
) -> torch.Tensor:
    x_q, activation_scale = fake_quant_uint_ste_with_scale(
        x,
        bits=input_bits,
        quantile=activation_quantile,
        fixed_scale=fixed_activation_scale,
    )
    weight_q, bias_q, weight_scale = fake_quant_weight_bias_per_output_ste_with_scale(
        weight_out_in.t().contiguous(), bias, bits=input_bits
    )
    output = F.linear(x_q, weight_q.t().contiguous(), bias_q)
    return add_decoded_ltsim_noise(
        output,
        activation_scale,
        weight_scale,
        noise_config,
        training=noise_training,
    )


def forward_pooled_strict_qat(
    model: PooledOpticalCNN,
    x: torch.Tensor,
    *,
    activation_quantile: float | None = None,
    input_bits: int = 4,
    noise_config: TorchLTSimNoiseConfig | None = None,
    noise_training: bool = True,
) -> torch.Tensor:
    pool_after = (True, False, True, False, True) if model.spec.early_pool else (False, True, False, True, True)
    for idx, do_pool in enumerate(pool_after, start=1):
        weight, bias, stride, padding, dilation = fold_conv_bn_differentiable(model, idx)
        x = quantized_conv2d_ste(
            x,
            weight,
            bias,
            stride,
            padding,
            dilation,
            activation_quantile=activation_quantile,
            input_bits=input_bits,
            noise_config=noise_config,
            noise_training=noise_training,
        )
        x = model.relu(x)
        if do_pool:
            x = model.pool(x)
    x = torch.flatten(x, 1)
    if model.spec.head_rank is None:
        return quantized_linear_ste(
            x,
            model.fc.weight,
            model.fc.bias,
            activation_quantile=activation_quantile,
            input_bits=input_bits,
            noise_config=noise_config,
            noise_training=noise_training,
        )
    x = quantized_linear_ste(
        x,
        model.fc1.weight,
        model.fc1.bias,
        activation_quantile=activation_quantile,
        input_bits=input_bits,
        noise_config=noise_config,
        noise_training=noise_training,
    )
    x = model.relu(x)
    return quantized_linear_ste(
        x,
        model.fc2.weight,
        model.fc2.bias,
        activation_quantile=activation_quantile,
        input_bits=input_bits,
        noise_config=noise_config,
        noise_training=noise_training,
    )


def forward_opticalcnn_strict_qat(
    model: OpticalCNN,
    x: torch.Tensor,
    *,
    activation_quantile: float | None = None,
    input_bits: int = 4,
    noise_config: TorchLTSimNoiseConfig | None = None,
    noise_training: bool = True,
) -> torch.Tensor:
    """Pure-Torch strict-QAT proxy for the three-stage stride CNN."""

    for conv in (model.conv1, model.conv2, model.conv3):
        x = quantized_conv2d_ste(
            x,
            conv.weight,
            conv.bias,
            conv.stride,
            conv.padding,
            conv.dilation,
            activation_quantile=activation_quantile,
            input_bits=input_bits,
            noise_config=noise_config,
            noise_training=noise_training,
        )
        x = model.relu(x)
    x = torch.flatten(x, 1)
    return quantized_linear_ste(
        x,
        model.fc.weight,
        model.fc.bias,
        activation_quantile=activation_quantile,
        input_bits=input_bits,
        noise_config=noise_config,
        noise_training=noise_training,
    )


def forward_tile_strict_qat(
    model: TileCodeNet | TileSoftmaxNet,
    x: torch.Tensor,
    *,
    activation_scales: Mapping[str, float] | None = None,
    activation_quantile: float | None = None,
    input_bits: int = 4,
    noise_config: TorchLTSimNoiseConfig | None = None,
    noise_training: bool = True,
) -> torch.Tensor:
    """Folded-BN strict-QAT proxy for TileCodeNet and its softmax control."""

    x = forward_tile_trunk_strict_qat(
        model,
        x,
        activation_scales=activation_scales,
        activation_quantile=activation_quantile,
        input_bits=input_bits,
        noise_config=noise_config,
        noise_training=noise_training,
    )
    scales = dict(activation_scales or {})
    return quantized_linear_ste(
        x,
        model.head.weight,
        model.head.bias,
        activation_quantile=activation_quantile,
        input_bits=input_bits,
        noise_config=noise_config,
        noise_training=noise_training,
        fixed_activation_scale=scales.get("head"),
    )


def forward_tile_trunk_strict_qat(
    model: TileCodeNet | TileSoftmaxNet,
    x: torch.Tensor,
    *,
    activation_scales: Mapping[str, float] | None = None,
    activation_quantile: float | None = None,
    input_bits: int = 4,
    noise_config: TorchLTSimNoiseConfig | None = None,
    noise_training: bool = True,
) -> torch.Tensor:
    """Return the strict folded/quantized 192-D trunk feature before the head.

    This is the host-training counterpart of
    :meth:`CompiledLTSimModel.forward_trunk`.  It makes a trunk-once contract
    explicit and lets a stochastic head be trained without silently rerunning
    or updating the convolutional backbone.
    """

    scales = dict(activation_scales or {})
    for index in range(1, 5):
        conv = getattr(model, f"conv{index}")
        bn = getattr(model, f"bn{index}")
        bias = (
            conv.bias
            if conv.bias is not None
            else torch.zeros(conv.out_channels, dtype=conv.weight.dtype, device=conv.weight.device)
        )
        bn_scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        weight = conv.weight * bn_scale.reshape(-1, 1, 1, 1)
        folded_bias = bn.bias + (bias - bn.running_mean) * bn_scale
        x = quantized_conv2d_ste(
            x,
            weight,
            folded_bias,
            conv.stride,
            conv.padding,
            conv.dilation,
            activation_quantile=activation_quantile,
            input_bits=input_bits,
            noise_config=noise_config,
            noise_training=noise_training,
            fixed_activation_scale=scales.get(f"conv{index}"),
        )
        x = model.relu(x)
    return torch.flatten(model.pool(x), 1)
