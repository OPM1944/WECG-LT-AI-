"""Hamming Fréchet medians on the deployed per-column int4 code lattice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn

from .gazelle_twin_qat import _quantize_weight_bias_ste
from .patch_pyramid import PyramidTailR32
from .qat import fold_conv_bn_differentiable


LAYER_NAMES = ("conv1", "conv2", "conv3", "conv4", "conv5", "head")


@dataclass(frozen=True)
class QuantizedLayer:
    codes: Tensor
    scales: Tensor
    dequantized: Tensor


def quantized_layer(model: PyramidTailR32, name: str, *, bits: int = 4) -> QuantizedLayer:
    if name == "head":
        weight = model.head.weight.t().contiguous()
        bias = model.head.bias
    elif name.startswith("conv"):
        index = int(name.removeprefix("conv"))
        folded, bias, _stride, _padding, _dilation = fold_conv_bn_differentiable(
            model, index
        )
        weight = folded.reshape(folded.shape[0], -1).t().contiguous()
    else:
        raise ValueError(f"unsupported layer: {name}")
    weight_q, bias_q, weight_codes, bias_codes, scales = _quantize_weight_bias_ste(
        weight, bias, bits=bits
    )
    return QuantizedLayer(
        codes=torch.cat((weight_codes, bias_codes[None]), dim=0).detach().cpu(),
        scales=scales.detach().cpu(),
        dequantized=torch.cat((weight_q, bias_q[None]), dim=0).detach().cpu(),
    )


def hamming_median_codes(codes: Sequence[Tensor]) -> Tensor:
    """Return the unique coordinate-wise majority for exactly three code tensors."""

    if len(codes) != 3:
        raise ValueError("the frozen Hamming median requires exactly three replicas")
    first, second, third = [value.detach().cpu() for value in codes]
    if first.shape != second.shape or first.shape != third.shape:
        raise ValueError("code tensors have different shapes")
    majority_exists = (first == second) | (first == third) | (second == third)
    if not bool(majority_exists.all()):
        raise ValueError("at least one code coordinate has no majority")
    return torch.where(
        first == second,
        first,
        torch.where(first == third, first, second),
    )


def median_scales(scales: Sequence[Tensor]) -> Tensor:
    if len(scales) != 3:
        raise ValueError("the frozen scale median requires exactly three replicas")
    stacked = torch.stack([value.detach().cpu().to(torch.float64) for value in scales])
    return stacked.median(dim=0).values.to(scales[0].dtype)


def code_consensus_layer(layers: Sequence[QuantizedLayer], *, qmax: int = 7):
    if len(layers) != 3:
        raise ValueError("the frozen consensus requires exactly three layers")
    codes = hamming_median_codes([layer.codes for layer in layers])
    scales = median_scales([layer.scales for layer in layers])
    max_abs = codes.abs().amax(dim=0)
    if not bool((max_abs == qmax).all()):
        bad = int((max_abs != qmax).sum().item())
        raise ValueError(f"consensus has {bad} columns outside the realizable full-scale cell")
    target = codes.to(torch.float32) * scales.reshape(1, -1).to(torch.float32)
    return codes, scales, target


@torch.no_grad()
def assign_folded_matrix(model: PyramidTailR32, name: str, matrix: Tensor) -> None:
    """Set raw parameters so folded Conv+BN or Linear equals ``matrix``."""

    if name == "head":
        expected = (model.feature_dim + 1, model.num_classes)
        if tuple(matrix.shape) != expected:
            raise ValueError(f"head matrix shape {tuple(matrix.shape)} != {expected}")
        model.head.weight.copy_(matrix[:-1].t().reshape_as(model.head.weight))
        model.head.bias.copy_(matrix[-1])
        return
    if not name.startswith("conv"):
        raise ValueError(f"unsupported layer: {name}")
    index = int(name.removeprefix("conv"))
    conv: nn.Conv2d = getattr(model, name)
    bn: nn.BatchNorm2d = getattr(model, f"bn{index}")
    expected = (conv.weight[0].numel() + 1, conv.out_channels)
    if tuple(matrix.shape) != expected:
        raise ValueError(f"{name} matrix shape {tuple(matrix.shape)} != {expected}")
    factor = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    if bool((factor.abs() < 1e-12).any()):
        raise ValueError(f"{name} BN fold factor is singular")
    folded_weight = matrix[:-1].t().reshape_as(conv.weight)
    folded_bias = matrix[-1]
    conv.weight.copy_(folded_weight / factor[:, None, None, None])
    if conv.bias is None:
        raise ValueError(f"{name} has no bias carrier")
    conv.bias.copy_((folded_bias - bn.bias) / factor + bn.running_mean)


@torch.no_grad()
def build_quantized_seed_median(
    carrier: PyramidTailR32,
    parents: Sequence[PyramidTailR32],
    *,
    bits: int = 4,
) -> tuple[dict[str, Tensor], dict[str, dict[str, float | int | bool]]]:
    """Materialize and verify the layerwise Hamming/scale median checkpoint."""

    if len(parents) != 3:
        raise ValueError("exactly three parent models are required")
    expected_codes: dict[str, Tensor] = {}
    expected_scales: dict[str, Tensor] = {}
    diagnostics: dict[str, dict[str, float | int | bool]] = {}
    for name in LAYER_NAMES:
        parent_layers = [quantized_layer(model, name, bits=bits) for model in parents]
        codes, scales, target = code_consensus_layer(parent_layers)
        assign_folded_matrix(carrier, name, target)
        expected_codes[name] = codes
        expected_scales[name] = scales

    for name in LAYER_NAMES:
        observed = quantized_layer(carrier, name, bits=bits)
        codes = expected_codes[name]
        scales = expected_scales[name]
        code_exact = torch.equal(observed.codes, codes)
        scale_max_abs = float((observed.scales - scales).abs().max().item())
        diagnostics[name] = {
            "values": int(codes.numel()),
            "columns": int(codes.shape[1]),
            "code_exact": code_exact,
            "code_exact_values": int((observed.codes == codes).sum().item()),
            "scale_max_abs_delta": scale_max_abs,
        }
        if not code_exact:
            raise RuntimeError(f"{name} failed exact consensus-code reconstruction")
    state = {name: value.detach().cpu() for name, value in carrier.state_dict().items()}
    return state, diagnostics
