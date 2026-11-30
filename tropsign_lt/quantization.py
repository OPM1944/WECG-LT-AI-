from __future__ import annotations

import torch


def quantize_uint(x: torch.Tensor, scale: float, *, bits: int) -> torch.Tensor:
    """Quantize nonnegative activations to LTsim-compatible unsigned codes."""

    if scale <= 0:
        raise ValueError("scale must be positive")
    if torch.any(x < -1e-6):
        raise ValueError("LTsim unsigned activations must be nonnegative")
    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported unsigned activation bits: {bits}")
    qmax = (1 << bits) - 1
    return torch.clamp(torch.round(x / scale), 0, qmax).to(torch.int32)


def quantize_uint4(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Quantize nonnegative activations to LTsim-compatible uint4 codes."""

    return quantize_uint(x, scale, bits=4)


def quantize_int4(weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Quantize signed weights to int4-like codes used by current LTsim wrappers."""

    max_abs = float(weight.detach().abs().max().item()) if weight.numel() else 0.0
    scale = max(max_abs / 7.0, 1e-6)
    quant = torch.clamp(torch.round(weight / scale), -8, 7).to(torch.int32)
    return quant, scale


def activation_scale_for_uint4(
    x: torch.Tensor,
    *,
    preserve_one: bool = True,
    quantile: float | None = None,
) -> float:
    """Choose an activation scale that also keeps a folded bias constant representable."""

    return activation_scale_for_uint(x, preserve_one=preserve_one, quantile=quantile, bits=4)


def activation_scale_for_uint(
    x: torch.Tensor,
    *,
    preserve_one: bool = True,
    quantile: float | None = None,
    bits: int = 4,
) -> float:
    """Choose an activation scale for LTsim unsigned integer inputs."""

    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported unsigned activation bits: {bits}")

    if x.numel() == 0:
        max_value = 0.0
    elif quantile is not None and 0.0 < quantile < 1.0:
        max_value = float(torch.quantile(x.detach().reshape(-1).to(torch.float32), quantile).item())
    else:
        max_value = float(x.detach().max().item())
    if preserve_one:
        max_value = max(max_value, 1.0)
    return max(max_value / float((1 << bits) - 1), 1e-6)
