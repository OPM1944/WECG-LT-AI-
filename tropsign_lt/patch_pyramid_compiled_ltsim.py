"""One-time strict LTsim compilation for PyramidTail-r32."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
from torch import Tensor

from .ltsim_layers import LTSimMVMRunner, MVMCache
from .model import fold_conv_bn
from .patch_pyramid import PyramidTailR32


@dataclass(frozen=True)
class CompiledTailConv:
    cache: MVMCache
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]
    activation_scale: float
    bias_correction: Tensor


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return value if isinstance(value, tuple) else (int(value), int(value))


class CompiledPyramidTailLTSim:
    """Compile five optical convolutions and the multi-scale classifier once."""

    def __init__(
        self,
        model: PyramidTailR32,
        runner: LTSimMVMRunner,
        *,
        activation_scales: Mapping[str, float],
        pad_to_native_tile: bool = False,
        strict_qat_bias_correction: bool = True,
    ) -> None:
        self.model = model.eval()
        self.runner = runner
        self.activation_scales = {
            str(key): float(value) for key, value in activation_scales.items()
        }
        expected = {*(f"conv{index}" for index in range(1, 6)), "head"}
        missing = sorted(expected.difference(self.activation_scales))
        if missing:
            raise ValueError(f"missing fixed activation scales: {missing}")
        self.strict_qat_bias_correction = bool(strict_qat_bias_correction)
        pad_k = 8 if pad_to_native_tile else None
        pad_n = 2 if pad_to_native_tile else None
        convs = []
        for index in range(1, 6):
            conv = getattr(model, f"conv{index}")
            bn = getattr(model, f"bn{index}")
            weight, bias = fold_conv_bn(conv, bn)
            cache = runner.build_cache(
                weight.reshape(weight.shape[0], -1).t().contiguous(),
                bias,
                fold_bias=True,
                pad_input_to_multiple=pad_k,
                pad_output_to_multiple=pad_n,
            )
            activation_scale = self.activation_scales[f"conv{index}"]
            convs.append(
                CompiledTailConv(
                    cache=cache,
                    kernel_size=_pair(conv.kernel_size),
                    stride=_pair(conv.stride),
                    padding=_pair(conv.padding),
                    dilation=_pair(conv.dilation),
                    activation_scale=activation_scale,
                    bias_correction=self._bias_correction(cache, activation_scale),
                )
            )
        self.convs = tuple(convs)
        self.head_cache = runner.build_cache(
            model.head.weight.detach().t().contiguous(),
            model.head.bias.detach(),
            fold_bias=True,
            pad_input_to_multiple=pad_k,
            pad_output_to_multiple=pad_n,
        )
        self.head_activation_scale = self.activation_scales["head"]
        self.head_bias_correction = self._bias_correction(
            self.head_cache, self.head_activation_scale
        )

    def _bias_correction(self, cache: MVMCache, activation_scale: float) -> Tensor:
        if not self.strict_qat_bias_correction:
            return torch.zeros(cache.out_dim, dtype=torch.float32)
        qmax = (1 << cache.input_bits) - 1
        one_code = int(np.clip(np.rint(1.0 / activation_scale), 0, qmax))
        represented_one = float(one_code) * float(activation_scale)
        bias_codes = cache.quant_weight_np[0, cache.in_dim, : cache.out_dim].astype(
            np.float32
        )
        scales = cache.weight_scale[: cache.out_dim].astype(np.float32)
        return torch.from_numpy(bias_codes * (1.0 - represented_one) * scales)

    @staticmethod
    def _add_bias_correction(value: Tensor, correction: Tensor) -> Tensor:
        shape = (1, correction.numel()) + (1,) * max(value.ndim - 2, 0)
        return value + correction.to(
            device=value.device, dtype=value.dtype
        ).reshape(shape)

    def _conv(self, x: Tensor, index: int) -> Tensor:
        compiled = self.convs[index - 1]
        value = self.runner.conv2d_cached(
            x,
            compiled.cache,
            kernel_size=compiled.kernel_size,
            stride=compiled.stride,
            padding=compiled.padding,
            dilation=compiled.dilation,
            activation_scale=compiled.activation_scale,
        )
        return self.model.relu(
            self._add_bias_correction(value, compiled.bias_correction)
        )

    @torch.no_grad()
    def __call__(self, x: Tensor) -> Tensor:
        for index in range(1, 5):
            x = self._conv(x, index)
        h4 = x
        h5 = self._conv(h4, 5)
        features = self.model._aggregate(h4, h5)
        logits = self.runner.linear_cached(
            features,
            self.head_cache,
            activation_scale=self.head_activation_scale,
        )
        return self._add_bias_correction(logits, self.head_bias_correction)

    def cache_shapes(self) -> dict[str, tuple[int, int]]:
        shapes = {
            f"conv{index}": (
                compiled.cache.padded_in_dim,
                compiled.cache.padded_out_dim,
            )
            for index, compiled in enumerate(self.convs, start=1)
        }
        shapes["head"] = (
            self.head_cache.padded_in_dim,
            self.head_cache.padded_out_dim,
        )
        return shapes
