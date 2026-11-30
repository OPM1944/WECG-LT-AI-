"""One-time LTsim compilation for repeated NoiseCode shots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor

from .codebook import build_decoder_weight_in_out
from .ltsim_layers import LTSimMVMRunner, MVMCache
from .model import fold_conv_bn
from .tile_code_net import TileCodeNet, TileSoftmaxNet


@dataclass(frozen=True)
class CompiledConv:
    cache: MVMCache
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]
    activation_scale: float | None


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return value if isinstance(value, tuple) else (int(value), int(value))


class CompiledLTSimModel:
    """Fold and quantize all static TileCodeNet weights exactly once.

    Dynamic activations are still quantized on each shot, while folded weights,
    integer weight codes, scales, bias augmentation, and NumPy conversion are
    reused.  Optional tile padding is exposed for matched latency sweeps but is
    disabled by default until native timing demonstrates a benefit.
    """

    def __init__(
        self,
        model: TileCodeNet | TileSoftmaxNet,
        runner: LTSimMVMRunner,
        *,
        head_runner: LTSimMVMRunner | None = None,
        activation_scales: Mapping[str, float] | None = None,
        pad_to_native_tile: bool = False,
    ) -> None:
        self.model = model.eval()
        self.runner = runner
        self.head_runner = runner if head_runner is None else head_runner
        if self.head_runner.input_bits != self.runner.input_bits:
            raise ValueError("trunk and head runners must use the same input bit width")
        self.activation_scales = dict(activation_scales or {})
        self.pad_to_native_tile = bool(pad_to_native_tile)
        pad_k = 8 if pad_to_native_tile else None
        pad_n = 2 if pad_to_native_tile else None

        convs: list[CompiledConv] = []
        for index in range(1, 5):
            conv = getattr(self.model, f"conv{index}")
            bn = getattr(self.model, f"bn{index}")
            weight, bias = fold_conv_bn(conv, bn)
            weight_in_out = weight.reshape(weight.shape[0], -1).t().contiguous()
            cache = runner.build_cache(
                weight_in_out,
                bias,
                fold_bias=True,
                pad_input_to_multiple=pad_k,
                pad_output_to_multiple=pad_n,
            )
            convs.append(
                CompiledConv(
                    cache=cache,
                    kernel_size=_pair(conv.kernel_size),
                    stride=_pair(conv.stride),
                    padding=_pair(conv.padding),
                    dilation=_pair(conv.dilation),
                    activation_scale=self.activation_scales.get(f"conv{index}"),
                )
            )
        self.convs = tuple(convs)
        self.head_cache = self.head_runner.build_cache(
            self.model.head.weight.detach().t().contiguous(),
            self.model.head.bias.detach(),
            fold_bias=True,
            pad_input_to_multiple=pad_k,
            pad_output_to_multiple=pad_n,
        )
        self.head_activation_scale = self.activation_scales.get("head")

    @torch.no_grad()
    def __call__(self, x: Tensor) -> Tensor:
        return self.forward_head(self.forward_trunk(x))

    @torch.no_grad()
    def forward_trunk(self, x: Tensor) -> Tensor:
        """Run the four compiled optical convolutions once and cache the pooled feature.

        Stochastic head-only experiments must call this method once per image,
        then call :meth:`forward_head` for every repeated observation.  Keeping
        this boundary explicit prevents hidden-layer randomness from being
        silently resampled and makes the MVM cost attributable.
        """

        for compiled in self.convs:
            x = self.runner.conv2d_cached(
                x,
                compiled.cache,
                kernel_size=compiled.kernel_size,
                stride=compiled.stride,
                padding=compiled.padding,
                dilation=compiled.dilation,
                activation_scale=compiled.activation_scale,
            )
            x = self.model.relu(x)
        return torch.flatten(self.model.pool(x), 1)

    @torch.no_grad()
    def forward_head(self, pooled: Tensor) -> Tensor:
        """Run only the compiled optical head on an already pooled feature."""

        if pooled.ndim != 2 or pooled.shape[1] != self.head_cache.in_dim:
            raise ValueError(
                f"pooled feature must have shape [batch,{self.head_cache.in_dim}]"
            )
        return self.head_runner.linear_cached(
            pooled,
            self.head_cache,
            activation_scale=self.head_activation_scale,
        )

    @torch.no_grad()
    def forward_with_intermediates(self, x: Tensor) -> dict[str, Tensor]:
        """Return raw native outputs at every compiled boundary for diagnostics."""

        trace: dict[str, Tensor] = {}
        for index, compiled in enumerate(self.convs, start=1):
            preact = self.runner.conv2d_cached(
                x,
                compiled.cache,
                kernel_size=compiled.kernel_size,
                stride=compiled.stride,
                padding=compiled.padding,
                dilation=compiled.dilation,
                activation_scale=compiled.activation_scale,
            )
            trace[f"conv{index}_preact"] = preact.detach().clone()
            x = self.model.relu(preact)
            trace[f"conv{index}_relu"] = x.detach().clone()
        pooled = torch.flatten(self.model.pool(x), 1)
        trace["pooled"] = pooled.detach().clone()
        logits = self.forward_head(pooled)
        trace["head_logits"] = logits.detach().clone()
        return trace

    def cache_shapes(self) -> dict[str, tuple[int, int]]:
        result = {
            f"conv{index}": (compiled.cache.padded_in_dim, compiled.cache.padded_out_dim)
            for index, compiled in enumerate(self.convs, start=1)
        }
        result["head"] = (self.head_cache.padded_in_dim, self.head_cache.padded_out_dim)
        return result


class CompiledOpticalCodeDecoder:
    """Fixed code decoder through LTsim MVM.

    ``__call__`` maps a probability or hard-bit vector in [0,1] to class
    scores at a fixed full-scale input. Multi-shot inference should decode
    each hard codeword through this path and then accumulate class scores.

    ``decode_counts`` is retained as a legacy attribution control. Although it
    represents integer counts exactly for T<=qmax, its native input amplitude
    grows with T. A non-amplitude-homogeneous LTsim transfer function can then
    change the prediction even when every repeated hard codeword is identical.
    """

    def __init__(
        self,
        codebook: Tensor,
        runner: LTSimMVMRunner,
        *,
        padded_outputs: int = 48,
        pad_to_native_tile: bool = False,
        activation_scale: float | None = None,
    ) -> None:
        self.codebook = codebook.detach().to(torch.float32).cpu().contiguous()
        self.num_classes = int(codebook.shape[0])
        self.code_bits = int(codebook.shape[1])
        self.padded_outputs = int(padded_outputs)
        self.runner = runner
        decoder_weight = build_decoder_weight_in_out(codebook, padded_outputs=padded_outputs)
        self.cache = runner.build_cache(
            decoder_weight,
            bias=None,
            fold_bias=False,
            pad_input_to_multiple=8 if pad_to_native_tile else None,
            pad_output_to_multiple=2 if pad_to_native_tile else None,
        )
        # p and 1-p lie in [0,1], so this fixed scale maps one exactly to qmax.
        self.activation_scale = (
            float(activation_scale)
            if activation_scale is not None
            else 1.0 / float((1 << runner.input_bits) - 1)
        )

    @torch.no_grad()
    def __call__(self, bit_probabilities: Tensor) -> Tensor:
        if bit_probabilities.ndim != 2 or bit_probabilities.shape[1] != self.code_bits:
            raise ValueError(f"bit_probabilities must have shape [batch,{self.code_bits}]")
        if torch.any(bit_probabilities < 0.0) or torch.any(bit_probabilities > 1.0):
            raise ValueError("bit probabilities must lie in [0,1]")
        decoder_input = torch.cat((bit_probabilities, 1.0 - bit_probabilities), dim=1)
        scores = self.runner.linear_cached(
            decoder_input,
            self.cache,
            activation_scale=self.activation_scale,
        )
        return scores[:, : self.num_classes]

    @torch.no_grad()
    def decode_counts(self, bit_counts: Tensor, shots: int) -> Tensor:
        if bit_counts.ndim != 2 or bit_counts.shape[1] != self.code_bits:
            raise ValueError(f"bit_counts must have shape [batch,{self.code_bits}]")
        qmax = (1 << self.runner.input_bits) - 1
        if shots <= 0 or shots > qmax:
            raise ValueError(f"shots must lie in [1,{qmax}] for exact integer decoding")
        if torch.any(bit_counts < 0.0) or torch.any(bit_counts > float(shots)):
            raise ValueError("bit counts must lie in [0,shots]")
        decoder_input = torch.cat((bit_counts, float(shots) - bit_counts), dim=1)
        scores = self.runner.linear_cached(decoder_input, self.cache, activation_scale=1.0)
        return scores[:, : self.num_classes]
