from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Union

import torch

from .ltsim_noise import LTSimNoiseCalibration


@dataclass(frozen=True)
class TorchLTSimNoiseConfig:
    """GPU-friendly LTsim output-code noise configuration.

    The stochastic term is sampled in LTsim output-code units and decoded with
    the same activation and per-output weight scales used by the electric QAT
    proxy. ``noise_mse_scale`` follows native LTsim semantics: it scales the
    exposed variance, so the standard deviation scales by its square root.
    """

    input_bits: int
    code_sigma: float
    noise_mse_scale: float = 1.0
    apply_in_eval: bool = True
    source: str = ""

    @classmethod
    def from_calibration(
        cls,
        calibration: LTSimNoiseCalibration,
        *,
        input_bits: int,
        noise_mse_scale: float = 1.0,
        noise_mse_is_variance: bool = True,
        differential: bool = True,
        include_uint_input_mapping: bool = True,
        use_gain: bool = False,
        apply_in_eval: bool = True,
    ) -> "TorchLTSimNoiseConfig":
        if noise_mse_scale < 0:
            raise ValueError("noise_mse_scale must be nonnegative")
        # The calibration helper gives the sigma at the instance's native
        # variance. Native noise_mse scaling changes sigma by sqrt(scale).
        sigma = calibration.output_code_noise_sigma(
            input_bits,
            scale=1.0,
            noise_mse_is_variance=noise_mse_is_variance,
            differential=differential,
            include_uint_input_mapping=include_uint_input_mapping,
            use_gain=use_gain,
        )
        if noise_mse_is_variance:
            sigma *= math.sqrt(noise_mse_scale)
        else:
            # When the field is explicitly interpreted as a standard
            # deviation, scale it directly rather than taking a second root.
            sigma *= noise_mse_scale
        return cls(
            input_bits=int(input_bits),
            code_sigma=float(sigma),
            noise_mse_scale=float(noise_mse_scale),
            apply_in_eval=bool(apply_in_eval),
            source=calibration.source,
        )

    @classmethod
    def from_code_sigma(
        cls,
        code_sigma: float,
        *,
        input_bits: int,
        apply_in_eval: bool = True,
        source: str = "empirical_fit",
    ) -> "TorchLTSimNoiseConfig":
        if code_sigma < 0:
            raise ValueError("code_sigma must be nonnegative")
        return cls(
            input_bits=int(input_bits),
            code_sigma=float(code_sigma),
            apply_in_eval=bool(apply_in_eval),
            source=source,
        )

    def should_apply(self, training: bool) -> bool:
        return bool(training or self.apply_in_eval) and self.code_sigma > 0.0


@dataclass(frozen=True)
class TorchLTSimChannelNoiseConfig:
    """Per-output-channel LTsim residual model in output-code units.

    ``code_mean`` and ``code_sigma`` are measured after subtracting the matched
    native noise-off output.  They are decoded with the same activation and
    weight scales as the strict PyTorch MVM proxy.  The tuples keep a frozen
    calibration profile immutable and cheap to serialize in experiment
    contracts.
    """

    input_bits: int
    code_mean: tuple[float, ...]
    code_sigma: tuple[float, ...]
    apply_in_eval: bool = True
    source: str = ""

    def __post_init__(self) -> None:
        if self.input_bits not in (2, 4, 8):
            raise ValueError(f"unsupported input_bits: {self.input_bits}")
        if not self.code_mean or len(self.code_mean) != len(self.code_sigma):
            raise ValueError("code_mean and code_sigma must have equal nonzero length")
        if any(not math.isfinite(value) for value in self.code_mean):
            raise ValueError("code_mean must contain only finite values")
        if any(not math.isfinite(value) or value < 0.0 for value in self.code_sigma):
            raise ValueError("code_sigma must contain finite nonnegative values")

    def should_apply(self, training: bool) -> bool:
        active = bool(training or self.apply_in_eval)
        return active and (
            any(value != 0.0 for value in self.code_mean)
            or any(value > 0.0 for value in self.code_sigma)
        )


TorchLTSimNoiseLike = Union[TorchLTSimNoiseConfig, TorchLTSimChannelNoiseConfig]


def add_decoded_ltsim_noise(
    output: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    config: TorchLTSimNoiseLike | None,
    *,
    training: bool,
) -> torch.Tensor:
    """Add output-code noise after an electric fake MVM and decode it.

    ``weight_scale`` is per output channel/feature. The function is shape
    generic for linear outputs ``[B, O]`` and convolution outputs
    ``[B, O, H, W]``.
    """

    if config is None or not config.should_apply(training):
        return output
    if int(config.input_bits) not in (2, 4, 8):
        raise ValueError(f"unsupported input_bits: {config.input_bits}")
    if weight_scale.ndim != 1 or weight_scale.numel() != output.shape[1]:
        raise ValueError("weight_scale must have one value per output channel")
    view_shape = (1, -1) + (1,) * (output.ndim - 2)
    decoded_scale = activation_scale.to(
        device=output.device, dtype=output.dtype
    ) * weight_scale.to(device=output.device, dtype=output.dtype).reshape(view_shape)
    if isinstance(config, TorchLTSimChannelNoiseConfig):
        if len(config.code_mean) != output.shape[1]:
            raise ValueError("channel noise profile does not match output channels")
        code_mean = torch.as_tensor(
            config.code_mean, device=output.device, dtype=output.dtype
        ).reshape(view_shape)
        code_sigma = torch.as_tensor(
            config.code_sigma, device=output.device, dtype=output.dtype
        ).reshape(view_shape)
        return output + (code_mean + torch.randn_like(output) * code_sigma) * decoded_scale
    decoded_sigma = decoded_scale * float(config.code_sigma)
    return output + torch.randn_like(output) * decoded_sigma
