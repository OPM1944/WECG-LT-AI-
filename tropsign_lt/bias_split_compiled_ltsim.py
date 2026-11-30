"""Bias-split LTsim compilation for the frozen PyramidTail-r32 model.

The canonical compiler appends a constant-one input so that the folded bias is
evaluated inside the optical MVM.  Every unaugmented PyramidTail ``K`` is
already a multiple of Gazelle's eight-wide input tile, so that extra column
forces one more physical K tile.  This experimental compiler preserves the
canonical joint weight/bias quantization, removes only the quantized bias row
from the optical cache, and adds its represented value as a channel-wise
scalar after the MVM.

No learned matrix, parameter, or MVM is added.  The canonical compiler remains
unchanged so its completed official-test evidence stays immutable.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import numpy as np
import torch
from torch import Tensor

from .ltsim_layers import LTSimMVMRunner, MVMCache
from .patch_pyramid import PyramidTailR32
from .patch_pyramid_compiled_ltsim import CompiledPyramidTailLTSim


def _round_up(value: int, multiple: int | None) -> int:
    if multiple is None:
        return int(value)
    if multiple <= 0:
        raise ValueError("padding multiple must be positive")
    return ((int(value) + int(multiple) - 1) // int(multiple)) * int(multiple)


def split_quantized_bias_cache(
    cache: MVMCache,
    *,
    activation_scale: float,
    strict_qat_bias_correction: bool,
    pad_input_to_multiple: int | None = None,
) -> tuple[MVMCache, Tensor]:
    """Remove an augmented bias row while preserving its quantization.

    The source cache must have been built from ``[W; b]``.  Its per-output
    scale and the integer codes for ``W`` are retained exactly.  The returned
    scalar is the same represented bias used by the canonical strict path:

    * with strict correction: ``q_b * scale_w``;
    * without correction: ``q_b * scale_w * represented_one``.
    """

    if not cache.fold_bias:
        raise ValueError("bias split requires a cache with an augmented bias row")
    if activation_scale <= 0.0:
        raise ValueError("activation_scale must be positive")
    if cache.quant_weight_np.ndim != 3 or cache.quant_weight_np.shape[0] != 1:
        raise ValueError("expected one batched LTsim weight matrix")
    if cache.quant_weight_np.shape[1] <= cache.in_dim:
        raise ValueError("source cache does not contain the folded bias row")

    padded_in_dim = _round_up(cache.in_dim, pad_input_to_multiple)
    quant_weight = np.zeros(
        (1, padded_in_dim, cache.padded_out_dim),
        dtype=cache.quant_weight_np.dtype,
    )
    quant_weight[:, : cache.in_dim, :] = cache.quant_weight_np[
        :, : cache.in_dim, : cache.padded_out_dim
    ]
    split_cache = MVMCache(
        quant_weight_np=quant_weight,
        weight_scale=cache.weight_scale.copy(),
        fold_bias=False,
        in_dim=cache.in_dim,
        out_dim=cache.out_dim,
        input_bits=cache.input_bits,
        padded_in_dim=padded_in_dim,
        padded_out_dim=cache.padded_out_dim,
    )

    bias_codes = cache.quant_weight_np[
        0, cache.in_dim, : cache.out_dim
    ].astype(np.float32)
    represented_one = 1.0
    if not strict_qat_bias_correction:
        qmax = (1 << cache.input_bits) - 1
        one_code = int(np.clip(np.rint(1.0 / activation_scale), 0, qmax))
        represented_one = float(one_code) * float(activation_scale)
    post_mvm_bias = bias_codes * cache.weight_scale[: cache.out_dim].astype(
        np.float32
    ) * represented_one
    return split_cache, torch.from_numpy(post_mvm_bias)


class CompiledPyramidTailBiasSplitLTSim(CompiledPyramidTailLTSim):
    """PyramidTail compiler with optical ``Wx`` and scalar electronic bias."""

    def __init__(
        self,
        model: PyramidTailR32,
        runner: LTSimMVMRunner,
        *,
        activation_scales: Mapping[str, float],
        pad_to_native_tile: bool = False,
        strict_qat_bias_correction: bool = True,
    ) -> None:
        super().__init__(
            model,
            runner,
            activation_scales=activation_scales,
            pad_to_native_tile=pad_to_native_tile,
            strict_qat_bias_correction=strict_qat_bias_correction,
        )
        pad_k = 8 if pad_to_native_tile else None

        converted = []
        for compiled in self.convs:
            cache, post_mvm_bias = split_quantized_bias_cache(
                compiled.cache,
                activation_scale=compiled.activation_scale,
                strict_qat_bias_correction=self.strict_qat_bias_correction,
                pad_input_to_multiple=pad_k,
            )
            converted.append(
                replace(
                    compiled,
                    cache=cache,
                    # The inherited execution path adds this tensor after the
                    # optical MVM.  It now contains the complete represented
                    # bias rather than only the constant-one correction.
                    bias_correction=post_mvm_bias,
                )
            )
        self.convs = tuple(converted)
        self.head_cache, self.head_bias_correction = split_quantized_bias_cache(
            self.head_cache,
            activation_scale=self.head_activation_scale,
            strict_qat_bias_correction=self.strict_qat_bias_correction,
            pad_input_to_multiple=pad_k,
        )

    def bias_split_contract(self) -> dict[str, object]:
        return {
            "mode": "optical_weight_mvm_plus_scalar_post_bias",
            "learned_mvm_count": 6,
            "electronic_matrix_macs": 0,
            "matrix_optical_ratio": 1.0,
            "joint_weight_bias_quantization_preserved": True,
            "cache_shapes": self.cache_shapes(),
        }
