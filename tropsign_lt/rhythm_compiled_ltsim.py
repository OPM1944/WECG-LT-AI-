"""One-time fixed-scale LTsim compilation for :mod:`rhythm_tail` models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch
from torch import Tensor

from .ltsim_layers import LTSimMVMRunner, MVMCache
from .model import fold_conv_bn
from .rhythm_tail import RhythmTail


@dataclass(frozen=True)
class CompiledRhythmConv:
    cache: MVMCache
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]
    activation_scale: float
    bias_correction: Tensor


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return value if isinstance(value, tuple) else (int(value), int(value))


class CompiledRhythmTailLTSim:
    """Compile folded BN and quantized weights once for strict/native parity.

    Matrix operations remain LTsim MVM calls.  ReLU, temporal pooling,
    concatenation and the small decoded-bias correction retain the same
    electronic boundary as the existing strict-QAT contract.
    """

    def __init__(
        self,
        model: RhythmTail,
        runner: LTSimMVMRunner,
        *,
        activation_scales: Mapping[str, float],
        pad_to_native_tile: bool = False,
        strict_qat_bias_correction: bool = True,
        head_replicas: int = 1,
    ) -> None:
        self.model = model.eval()
        self.runner = runner
        self.activation_scales = {
            str(name): float(value) for name, value in activation_scales.items()
        }
        expected = {
            *(f"conv{index}" for index in range(1, model.num_conv_layers + 1)),
            "head",
        }
        missing = sorted(expected.difference(self.activation_scales))
        if missing:
            raise ValueError(f"missing fixed activation scales: {missing}")
        self.strict_qat_bias_correction = bool(strict_qat_bias_correction)
        if head_replicas <= 0:
            raise ValueError("head_replicas must be positive")
        self.head_replicas = int(head_replicas)
        self.head_outputs = int(model.head.out_features)
        pad_k = 8 if pad_to_native_tile else None
        pad_n = 2 if pad_to_native_tile else None
        convs: list[CompiledRhythmConv] = []
        for index in range(1, model.num_conv_layers + 1):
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
            scale = self.activation_scales[f"conv{index}"]
            convs.append(
                CompiledRhythmConv(
                    cache=cache,
                    kernel_size=_pair(conv.kernel_size),
                    stride=_pair(conv.stride),
                    padding=_pair(conv.padding),
                    dilation=_pair(conv.dilation),
                    activation_scale=scale,
                    bias_correction=self._bias_correction(cache, scale),
                )
            )
        self.convs = tuple(convs)
        head_weight = model.head.weight.detach().t().contiguous()
        head_bias = model.head.bias.detach()
        if self.head_replicas > 1:
            # Layout is [class_0, class_1, ..., class_K] repeated R times.
            # The columns are exact integer-code replicas and add no unique
            # learned parameters; native LTsim supplies independent spatial
            # output-noise observations within the same final MVM call.
            head_weight = head_weight.repeat(1, self.head_replicas)
            head_bias = head_bias.repeat(self.head_replicas)
        self.head_cache = runner.build_cache(
            head_weight,
            head_bias,
            fold_bias=True,
            pad_input_to_multiple=pad_k,
            pad_output_to_multiple=pad_n,
        )
        self.head_activation_scale = self.activation_scales["head"]
        self.head_bias_correction = self._bias_correction(
            self.head_cache,
            self.head_activation_scale,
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
            device=value.device,
            dtype=value.dtype,
        ).reshape(shape)

    @torch.no_grad()
    def __call__(self, x: Tensor) -> Tensor:
        self.model._validate_input(x)
        x = self.model._temporal_unshuffle(x)
        activations: list[Tensor] = []
        for layer_index, compiled in enumerate(self.convs):
            x = self.runner.conv2d_cached(
                x,
                compiled.cache,
                kernel_size=compiled.kernel_size,
                stride=compiled.stride,
                padding=compiled.padding,
                dilation=compiled.dilation,
                activation_scale=compiled.activation_scale,
            )
            x = self._add_bias_correction(x, compiled.bias_correction)
            x = self.model.relu(x)
            x = self.model._post_conv(x, layer_index)
            activations.append(x)
        features = self.model._aggregate(activations)
        logits = self.runner.linear_cached(
            features,
            self.head_cache,
            activation_scale=self.head_activation_scale,
        )
        logits = self._add_bias_correction(logits, self.head_bias_correction)
        if self.head_replicas > 1:
            logits = logits.reshape(
                *logits.shape[:-1], self.head_replicas, self.head_outputs
            ).mean(dim=-2)
        return logits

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
