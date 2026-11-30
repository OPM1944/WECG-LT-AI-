from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .ltsim_noise import LTSimNoiseCalibration
from .quantization import activation_scale_for_uint, quantize_int4, quantize_uint


@dataclass(frozen=True)
class MVMCache:
    """Quantized `in_dim -> out_dim` matrix for the LTsim unsigned-int call path."""

    quant_weight_np: np.ndarray
    weight_scale: np.ndarray
    fold_bias: bool
    in_dim: int
    out_dim: int
    input_bits: int
    padded_in_dim: int
    padded_out_dim: int


class LTSimMVMRunner:
    """Run nonnegative activations through LTsim-backed MVM calls.

    The current competition-proven path feeds `uint4` activations and signed
    int4-like weights into a Gazelle `8a8w12o` instance. Lower-bit experiments
    should be modeled as codebook restrictions or post-readout baselines, not as
    a claim that the native instance ADC has been switched to 1/2 bits.
    """

    def __init__(
        self,
        simulator: Any,
        *,
        activation_quantile: float | None = None,
        input_bits: int = 4,
        code_noise_sigma: float = 0.0,
        code_noise_seed: int | None = None,
        noise_calibration: LTSimNoiseCalibration | None = None,
        whitebox_noise_scale: float = 1.0,
        whitebox_noise_mse_is_variance: bool = True,
        whitebox_noise_use_gain: bool = False,
    ):
        if input_bits not in (2, 4, 8):
            raise ValueError(f"unsupported LTsim input_bits: {input_bits}")
        if code_noise_sigma < 0:
            raise ValueError("code_noise_sigma must be nonnegative")
        if whitebox_noise_scale < 0:
            raise ValueError("whitebox_noise_scale must be nonnegative")
        self.simulator = simulator
        self.activation_quantile = activation_quantile
        self.input_bits = int(input_bits)
        self.code_noise_sigma = float(code_noise_sigma)
        self.noise_calibration = noise_calibration
        self.whitebox_noise_scale = float(whitebox_noise_scale)
        self.whitebox_noise_mse_is_variance = bool(whitebox_noise_mse_is_variance)
        self.whitebox_noise_use_gain = bool(whitebox_noise_use_gain)
        self._noise_rng = np.random.default_rng(code_noise_seed)

    def build_cache(
        self,
        weight_in_out: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        fold_bias: bool = True,
        pad_input_to_multiple: int | None = None,
        pad_output_to_multiple: int | None = None,
    ) -> MVMCache:
        matrix = self._augment_weight(weight_in_out, bias, fold_bias=fold_bias)
        padded_in_dim = _round_up(int(matrix.shape[0]), pad_input_to_multiple)
        padded_out_dim = _round_up(int(matrix.shape[1]), pad_output_to_multiple)
        if padded_in_dim != matrix.shape[0] or padded_out_dim != matrix.shape[1]:
            padded = matrix.new_zeros((padded_in_dim, padded_out_dim))
            padded[: matrix.shape[0], : matrix.shape[1]] = matrix
            matrix = padded
        quant_weight, weight_scale = quantize_int_per_output(matrix.detach().cpu(), bits=self.input_bits)
        return MVMCache(
            quant_weight_np=quant_weight.unsqueeze(0).numpy(),
            weight_scale=weight_scale.numpy(),
            fold_bias=bool(fold_bias and bias is not None),
            in_dim=int(weight_in_out.shape[0]),
            out_dim=int(weight_in_out.shape[1]),
            input_bits=self.input_bits,
            padded_in_dim=padded_in_dim,
            padded_out_dim=padded_out_dim,
        )

    def linear(
        self,
        x: torch.Tensor,
        weight_in_out: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        fold_bias: bool = True,
        activation_scale: float | None = None,
    ) -> torch.Tensor:
        cache = self.build_cache(weight_in_out, bias, fold_bias=fold_bias)
        return self.linear_cached(x, cache, activation_scale=activation_scale)

    def linear_cached(
        self,
        x: torch.Tensor,
        cache: MVMCache,
        *,
        activation_scale: float | None = None,
    ) -> torch.Tensor:
        if cache.input_bits != self.input_bits:
            raise ValueError(
                f"cache uses uint{cache.input_bits}, but runner is configured for uint{self.input_bits}"
            )
        if x.shape[-1] != cache.in_dim:
            raise ValueError(f"cached MVM expects input width {cache.in_dim}, got {x.shape[-1]}")
        x_run = self._augment_input(x, cache.fold_bias)
        out_shape = (*x.shape[:-1], cache.out_dim)
        if x_run.shape[-1] < cache.padded_in_dim:
            x_run = F.pad(x_run, (0, cache.padded_in_dim - x_run.shape[-1]))
        elif x_run.shape[-1] > cache.padded_in_dim:
            raise ValueError("cached padded input dimension is smaller than the augmented input")
        x_run = x_run.reshape(-1, x_run.shape[-1])
        if activation_scale is None:
            scale = activation_scale_for_uint(x_run, quantile=self.activation_quantile, bits=cache.input_bits)
        else:
            scale = float(activation_scale)
            if scale <= 0.0:
                raise ValueError("activation_scale must be positive")
        q_np = quantize_uint(x_run, scale, bits=cache.input_bits).unsqueeze(0).cpu().numpy()
        y = self.simulator(q_np, cache.quant_weight_np, inputType=f"uint{cache.input_bits}")
        y_np = np.asarray(y, dtype=np.float32)
        y_np = self._apply_output_code_noise(y_np, cache.input_bits)
        y_t = torch.as_tensor(y_np, dtype=torch.float32, device=x.device).squeeze(0)
        weight_scale = torch.as_tensor(cache.weight_scale, dtype=torch.float32, device=x.device)
        decoded = y_t * (scale * weight_scale)
        return decoded[:, : cache.out_dim].reshape(out_shape)

    def conv2d_cached(
        self,
        x: torch.Tensor,
        cache: MVMCache,
        *,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int],
        padding: int | tuple[int, int],
        dilation: int | tuple[int, int] = 1,
        activation_scale: float | None = None,
    ) -> torch.Tensor:
        """Run im2col convolution with a precompiled weight cache."""

        if torch.any(x < -1e-6):
            raise ValueError("strict optical conv received negative activations")
        patches = F.unfold(
            x,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride,
        ).transpose(1, 2)
        expected_in = int(x.shape[1]) * _pair(kernel_size)[0] * _pair(kernel_size)[1]
        if cache.in_dim != expected_in:
            raise ValueError(f"cached conv expects flattened K={cache.in_dim}, but input produces K={expected_in}")
        y = self.linear_cached(patches, cache, activation_scale=activation_scale)
        out_h, out_w = _conv_output_hw_params(x, kernel_size, stride, padding, dilation)
        return y.transpose(1, 2).reshape(x.size(0), cache.out_dim, out_h, out_w)

    def conv2d(
        self,
        x: torch.Tensor,
        conv: torch.nn.Conv2d,
        *,
        fold_bias: bool = True,
    ) -> torch.Tensor:
        return self.conv2d_params(
            x,
            conv.weight.detach(),
            conv.bias.detach() if conv.bias is not None else None,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            fold_bias=fold_bias,
        )

    def conv2d_params(
        self,
        x: torch.Tensor,
        weight_oihw: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        stride: int | tuple[int, int],
        padding: int | tuple[int, int],
        dilation: int | tuple[int, int] = 1,
        fold_bias: bool = True,
    ) -> torch.Tensor:
        if torch.any(x < -1e-6):
            raise ValueError("strict optical conv received negative activations")
        patches = F.unfold(
            x,
            kernel_size=weight_oihw.shape[-2:],
            dilation=dilation,
            padding=padding,
            stride=stride,
        ).transpose(1, 2)
        out_channels = int(weight_oihw.shape[0])
        weight = weight_oihw.detach().reshape(out_channels, -1).t().contiguous()
        y = self.linear(patches, weight, bias.detach() if bias is not None else None, fold_bias=fold_bias)
        out_h, out_w = _conv_output_hw_params(x, weight_oihw.shape[-2:], stride, padding, dilation)
        return y.transpose(1, 2).reshape(x.size(0), out_channels, out_h, out_w)

    @staticmethod
    def _augment_weight(
        weight_in_out: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        fold_bias: bool,
    ) -> torch.Tensor:
        matrix = weight_in_out.detach().to(torch.float32)
        if bias is None or not fold_bias:
            return matrix
        b = bias.detach().to(torch.float32).reshape(1, -1)
        return torch.cat([matrix, b], dim=0)

    @staticmethod
    def _augment_input(x: torch.Tensor, fold_bias: bool) -> torch.Tensor:
        if not fold_bias:
            return x
        ones = torch.ones(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
        return torch.cat([x, ones], dim=-1)

    def _apply_output_code_noise(self, y_np: np.ndarray, input_bits: int) -> np.ndarray:
        if self.noise_calibration is not None and self.whitebox_noise_scale > 0:
            sigma = self.noise_calibration.output_code_noise_sigma(
                input_bits,
                scale=self.whitebox_noise_scale,
                noise_mse_is_variance=self.whitebox_noise_mse_is_variance,
                use_gain=self.whitebox_noise_use_gain,
            )
            if sigma > 0:
                return y_np + self._noise_rng.normal(0.0, sigma, size=y_np.shape).astype(np.float32)
            return y_np
        if self.code_noise_sigma > 0:
            return y_np + self._noise_rng.normal(0.0, self.code_noise_sigma, size=y_np.shape).astype(np.float32)
        return y_np


def quantize_int4_per_output(weight_in_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Column-wise int4 quantization for `in_dim -> out_dim` optical weights."""

    return quantize_int_per_output(weight_in_out, bits=4)


def quantize_int_per_output(weight_in_out: torch.Tensor, *, bits: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Column-wise signed integer quantization for `in_dim -> out_dim` optical weights."""

    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported signed weight bits: {bits}")
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    max_abs = weight_in_out.detach().abs().amax(dim=0).clamp_min(1e-6)
    scale = max_abs / float(qmax)
    quant = torch.clamp(torch.round(weight_in_out / scale.reshape(1, -1)), qmin, qmax).to(torch.int32)
    return quant, scale.to(torch.float32)


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, tuple):
        return value
    return (int(value), int(value))


def _round_up(value: int, multiple: int | None) -> int:
    if multiple is None:
        return int(value)
    if multiple <= 0:
        raise ValueError("padding multiple must be positive")
    return ((int(value) + int(multiple) - 1) // int(multiple)) * int(multiple)


def _conv_output_hw(x: torch.Tensor, conv: torch.nn.Conv2d) -> tuple[int, int]:
    return _conv_output_hw_params(x, conv.kernel_size, conv.stride, conv.padding, conv.dilation)


def _conv_output_hw_params(
    x: torch.Tensor,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int],
    padding: int | tuple[int, int],
    dilation: int | tuple[int, int],
) -> tuple[int, int]:
    kh, kw = _pair(kernel_size)
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    h = (x.size(-2) + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    w = (x.size(-1) + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    return int(h), int(w)
