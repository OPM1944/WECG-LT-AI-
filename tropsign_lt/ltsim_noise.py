from __future__ import annotations

from dataclasses import dataclass
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np


CALIBRATION_NAMES = ("noise_mse", "gain", "real_lsb", "offset", "offset_error", "scaling_factor")


@dataclass(frozen=True)
class LTSimNoiseCalibration:
    """White-box calibration fields exposed by the Gazelle LTsim model.

    The simulator's decompiled upper path injects `noise_mse` after LUT lookup,
    then maps it through `real_lsb` and the final `scaling_factor`. This class
    provides a fast host-side equivalent output-code sigma for fake-backend
    ablations. It is not a replacement for native LTsim evaluation.
    """

    noise_mse: np.ndarray
    real_lsb: np.ndarray
    scaling_factor: np.ndarray
    gain: np.ndarray | None = None
    offset: np.ndarray | None = None
    offset_error: np.ndarray | None = None
    source: str = ""
    native_bitwidth: int = 8

    @classmethod
    def from_instance_path(cls, instance_path: str | Path) -> "LTSimNoiseCalibration":
        root = Path(instance_path)
        arrays: dict[str, np.ndarray] = {}
        for name in CALIBRATION_NAMES:
            path = root / f"{name}.inst"
            if path.exists():
                with path.open("rb") as f:
                    arrays[name] = np.asarray(pickle.load(f), dtype=np.float64)
        return cls.from_mapping(arrays, source=str(root))

    @classmethod
    def from_json(cls, path: str | Path) -> "LTSimNoiseCalibration":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        calibration = payload.get("summary", {}).get("calibration", payload.get("calibration", payload))
        arrays: dict[str, np.ndarray] = {}
        for name in CALIBRATION_NAMES:
            value = calibration.get(name)
            if isinstance(value, dict) and "values" in value:
                value = value["values"]
            if value is not None:
                arrays[name] = np.asarray(value, dtype=np.float64)
        return cls.from_mapping(arrays, source=str(path))

    @classmethod
    def from_model(cls, model: Any, *, source: str = "model") -> "LTSimNoiseCalibration":
        arrays: dict[str, np.ndarray] = {}
        for name in CALIBRATION_NAMES:
            if hasattr(model, name):
                arrays[name] = _as_numpy(getattr(model, name))
        return cls.from_mapping(arrays, source=source)

    @classmethod
    def from_mapping(cls, arrays: dict[str, Any], *, source: str = "") -> "LTSimNoiseCalibration":
        normalized = {name: _as_numpy(value) for name, value in arrays.items() if value is not None}
        missing = [name for name in ("noise_mse", "real_lsb", "scaling_factor") if name not in normalized]
        if missing:
            raise KeyError(f"missing LTsim noise calibration fields: {missing}")
        return cls(
            noise_mse=normalized["noise_mse"],
            gain=normalized.get("gain"),
            real_lsb=normalized["real_lsb"],
            offset=normalized.get("offset"),
            offset_error=normalized.get("offset_error"),
            scaling_factor=normalized["scaling_factor"],
            source=source,
        )

    def output_code_noise_sigma(
        self,
        input_bits: int,
        *,
        scale: float = 1.0,
        noise_mse_is_variance: bool = True,
        differential: bool = True,
        include_uint_input_mapping: bool = True,
        use_gain: bool = False,
    ) -> float:
        """Estimate final output-code sigma for the runner's fake backend.

        Default interpretation follows the local white-box report:
        `sqrt(noise_mse) / real_lsb` is the branch ADC-code noise scale. The
        optional `use_gain` path is kept for experiments because the decompiled
        code also names a `gain` multiply, but prior local calibration matched
        better without applying it here.
        """

        if scale < 0:
            raise ValueError("whitebox noise scale must be nonnegative")
        branch_noise = float(np.mean(self.noise_mse.astype(np.float64)))
        if branch_noise < 0:
            raise ValueError("noise_mse contains negative values")
        branch_std = math.sqrt(branch_noise) if noise_mse_is_variance else branch_noise
        lsb = float(np.mean(np.maximum(self.real_lsb.astype(np.float64), 1e-12)))
        adc_code_sigma = branch_std / lsb
        if use_gain:
            if self.gain is None:
                raise ValueError("gain is unavailable in this calibration")
            adc_code_sigma *= float(np.mean(self.gain.astype(np.float64)))
        if differential:
            adc_code_sigma *= math.sqrt(2.0)
        return float(adc_code_sigma * self.output_code_scale(input_bits, include_uint_input_mapping=include_uint_input_mapping) * scale)

    def output_code_scale(self, input_bits: int, *, include_uint_input_mapping: bool = True) -> float:
        scale = float(np.mean(self.scaling_factor.astype(np.float64)))
        denom = self.weight_mapping_factor(input_bits)
        if include_uint_input_mapping:
            denom *= self.uint_input_mapping_factor(input_bits)
        return scale / max(denom, 1e-12)

    def summary(self, *, input_bits: int | None = None) -> dict[str, object]:
        payload: dict[str, object] = {
            "source": self.source,
            "noise_mse_mean": float(np.mean(self.noise_mse.astype(np.float64))),
            "real_lsb_mean": float(np.mean(self.real_lsb.astype(np.float64))),
            "scaling_factor_mean": float(np.mean(self.scaling_factor.astype(np.float64))),
        }
        if self.gain is not None:
            payload["gain_mean"] = float(np.mean(self.gain.astype(np.float64)))
        if self.offset is not None:
            payload["offset_mean"] = float(np.mean(self.offset.astype(np.float64)))
        if input_bits is not None:
            payload["input_bits"] = int(input_bits)
            payload["weight_mapping_factor"] = float(self.weight_mapping_factor(input_bits))
            payload["uint_input_mapping_factor"] = float(self.uint_input_mapping_factor(input_bits))
            payload["output_code_sigma_estimate"] = self.output_code_noise_sigma(input_bits)
        return payload

    def weight_mapping_factor(self, input_bits: int) -> float:
        _validate_bits(input_bits)
        if input_bits >= self.native_bitwidth:
            return 1.0
        return float(2 ** (self.native_bitwidth - input_bits))

    def uint_input_mapping_factor(self, input_bits: int) -> float:
        _validate_bits(input_bits)
        if input_bits >= self.native_bitwidth:
            return 1.0
        return float((2**self.native_bitwidth - 1) / ((2**input_bits) - 1))


def load_ltsim_noise_calibration(source: str | Path) -> LTSimNoiseCalibration:
    path = Path(source)
    if path.is_dir():
        return LTSimNoiseCalibration.from_instance_path(path)
    if path.suffix.lower() == ".json":
        return LTSimNoiseCalibration.from_json(path)
    raise ValueError(f"unsupported calibration source: {source}")


def _validate_bits(input_bits: int) -> None:
    if int(input_bits) not in (2, 4, 8):
        raise ValueError(f"unsupported LTsim input_bits: {input_bits}")


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64)
