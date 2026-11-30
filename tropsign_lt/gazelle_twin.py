from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import torch


SUPPORTED_UNSIGNED_INPUTS = {"uint2": 2, "uint4": 4, "uint8": 8}


def uint_mapping_factor(native_bits: int, input_bits: int) -> int:
    """Return LTsim's unsigned input-code expansion factor."""

    _validate_precision(native_bits, input_bits)
    return (2**native_bits - 1) // (2**input_bits - 1)


def signed_mapping_factor(native_bits: int, input_bits: int) -> int:
    """Return LTsim's signed weight-code expansion factor."""

    _validate_precision(native_bits, input_bits)
    positive = (2 ** (native_bits - 1)) // (2 ** (input_bits - 1))
    negative = (2 ** (native_bits - 1) - 1) // (2 ** (input_bits - 1) - 1)
    return min(positive, negative)


def compressed_lut_indices(
    *,
    input_precision: int,
    weight_precision: int,
    input_bits: int,
) -> np.ndarray:
    """Reproduce ``ApprxPICPyTorch._index_calc`` for an unsigned call."""

    input_factor = uint_mapping_factor(input_precision, input_bits)
    weight_factor = signed_mapping_factor(weight_precision, input_bits)
    code_count = 1 << input_bits
    values = [
        input_code * input_factor * (1 << weight_precision)
        + weight_code * weight_factor
        for input_code in range(code_count)
        for weight_code in range(code_count)
    ]
    return np.asarray(values, dtype=np.int64)


@dataclass(frozen=True)
class GazelleTwinInstance:
    """Trusted Gazelle calibration and LUT state needed by the digital twin."""

    mapping_sum0: np.ndarray
    mapping_sum1: np.ndarray
    noise_mse: np.ndarray
    gain: np.ndarray
    real_lsb: np.ndarray
    offset_error: np.ndarray
    offset: np.ndarray
    scaling_factor: np.ndarray
    source: str = ""
    physical_k: int = 8
    physical_n: int = 2
    input_precision: int = 8
    weight_precision: int = 8
    output_precision: int = 12

    @classmethod
    def from_instance_path(cls, instance_path: str | Path) -> "GazelleTwinInstance":
        """Load a trusted LTsim instance directory without importing LTsim."""

        root = Path(instance_path)
        values = {
            name: _load_pickle_array(root / f"{name}.inst")
            for name in (
                "mapping_sum0",
                "mapping_sum1",
                "noise_mse",
                "gain",
                "real_lsb",
                "offset_error",
                "offset",
                "scaling_factor",
            )
        }
        instance = cls(**values, source=str(root))
        instance.validate()
        return instance

    def validate(self) -> None:
        expected_lut_shape = (
            self.physical_n,
            self.physical_k,
            1 << (self.input_precision + self.weight_precision),
        )
        for name in ("mapping_sum0", "mapping_sum1"):
            value = np.asarray(getattr(self, name))
            if value.shape != expected_lut_shape:
                raise ValueError(
                    f"{name} has shape {value.shape}, expected {expected_lut_shape}"
                )
        for name in (
            "noise_mse",
            "gain",
            "real_lsb",
            "offset_error",
            "offset",
            "scaling_factor",
        ):
            value = np.asarray(getattr(self, name)).reshape(-1)
            if value.shape != (self.physical_n,):
                raise ValueError(
                    f"{name} has shape {value.shape}, expected {(self.physical_n,)}"
                )
        if np.any(np.asarray(self.real_lsb) <= 0):
            raise ValueError("real_lsb must be positive")
        if np.any(np.asarray(self.noise_mse) < 0):
            raise ValueError("noise_mse must be nonnegative")

    def compressed_lut(self, input_bits: int) -> np.ndarray:
        """Return LUTs as ``[mapping_branch, physical_k, physical_n, code]``."""

        if input_bits not in SUPPORTED_UNSIGNED_INPUTS.values():
            raise ValueError(f"unsupported input bits: {input_bits}")
        indices = compressed_lut_indices(
            input_precision=self.input_precision,
            weight_precision=self.weight_precision,
            input_bits=input_bits,
        )
        branches = np.stack(
            [
                np.asarray(self.mapping_sum0, dtype=np.float32)[..., indices],
                np.asarray(self.mapping_sum1, dtype=np.float32)[..., indices],
            ],
            axis=0,
        )
        return np.ascontiguousarray(branches.transpose(0, 2, 1, 3))

    def mapping_factor(self, input_bits: int) -> int:
        return uint_mapping_factor(
            self.input_precision, input_bits
        ) * signed_mapping_factor(self.weight_precision, input_bits)


class GazelleTwinSimulator:
    """Standalone CPU twin of the Gazelle integer-MVM boundary used by TropSign-LT.

    The callable interface intentionally matches ``entrance.ApprxPICPyTorch``
    for the unsigned ``uint2/uint4/uint8`` paths consumed by
    :class:`~tropsign_lt.ltsim_layers.LTSimMVMRunner`. It reproduces the
    recovered LUT, differential ADC, rounding, clipping and output scaling
    order. Noise-on samples are distributional twins; they are not expected to
    share sample-wise random numbers with native LTsim.
    """

    def __init__(
        self,
        instance: GazelleTwinInstance | str | Path,
        *,
        noise_scale: float = 1.0,
        seed: int | None = None,
        row_chunk_size: int = 1024,
    ) -> None:
        if noise_scale < 0:
            raise ValueError("noise_scale must be nonnegative")
        if row_chunk_size <= 0:
            raise ValueError("row_chunk_size must be positive")
        if not isinstance(instance, GazelleTwinInstance):
            instance = GazelleTwinInstance.from_instance_path(instance)
        instance.validate()
        self.instance = instance
        self.noise_scale = float(noise_scale)
        self.row_chunk_size = int(row_chunk_size)
        self._luts = {
            bits: instance.compressed_lut(bits)
            for bits in SUPPORTED_UNSIGNED_INPUTS.values()
        }
        self._torch_luts = {
            bits: torch.from_numpy(value) for bits, value in self._luts.items()
        }
        self._torch_generator = torch.Generator(device="cpu")
        if seed is None:
            self._torch_generator.seed()
        else:
            self._torch_generator.manual_seed(int(seed))

    def __call__(
        self,
        x: Any,
        weight: Any,
        inputType: str = "uint4",
        **_: Any,
    ) -> np.ndarray:
        if inputType not in SUPPORTED_UNSIGNED_INPUTS:
            raise ValueError(
                "GazelleTwinSimulator supports only unsigned uint2/uint4/uint8 "
                f"calls, got {inputType!r}"
            )
        input_bits = SUPPORTED_UNSIGNED_INPUTS[inputType]
        x_array = _as_integer_array(x, name="input")
        weight_array = _as_integer_array(weight, name="weight")
        if x_array.ndim != 3:
            raise ValueError(f"input must have shape [B,M,K], got {x_array.shape}")
        if weight_array.ndim != 3 or weight_array.shape[0] != 1:
            raise ValueError(
                "weight must have shape [1,K,N], got " f"{weight_array.shape}"
            )
        if x_array.shape[-1] != weight_array.shape[1]:
            raise ValueError(
                f"input K={x_array.shape[-1]} does not match weight K={weight_array.shape[1]}"
            )
        _validate_codes(x_array, weight_array, input_bits=input_bits)
        return self._forward_unsigned(x_array, weight_array[0], input_bits=input_bits)

    def _forward_unsigned(
        self,
        x: np.ndarray,
        weight: np.ndarray,
        *,
        input_bits: int,
    ) -> np.ndarray:
        batch, rows_per_batch, k_dim = (int(value) for value in x.shape)
        n_dim = int(weight.shape[1])
        k_pad = _round_up(k_dim, self.instance.physical_k)
        n_pad = _round_up(n_dim, self.instance.physical_n)

        x_padded = np.zeros((batch * rows_per_batch, k_pad), dtype=np.int64)
        x_padded[:, :k_dim] = x.reshape(batch * rows_per_batch, k_dim)
        weight_padded = np.zeros((k_pad, n_pad), dtype=np.int64)
        weight_padded[:k_dim, :n_dim] = weight

        output = np.zeros((batch * rows_per_batch, n_pad), dtype=np.int32)
        k_tiles = k_pad // self.instance.physical_k
        x_tiles = x_padded.reshape(
            batch * rows_per_batch, k_tiles, self.instance.physical_k
        ).transpose(1, 0, 2)

        for n_start in range(0, n_pad, self.instance.physical_n):
            weight_tile = weight_padded[
                :, n_start : n_start + self.instance.physical_n
            ].reshape(k_tiles, self.instance.physical_k, self.instance.physical_n)
            for row_start in range(0, x_tiles.shape[1], self.row_chunk_size):
                row_stop = min(row_start + self.row_chunk_size, x_tiles.shape[1])
                x_chunk = x_tiles[:, row_start:row_stop]
                tile_codes = self._matmul_tiles(
                    x_chunk,
                    weight_tile,
                    input_bits=input_bits,
                )
                output[
                    row_start:row_stop,
                    n_start : n_start + self.instance.physical_n,
                ] = tile_codes.sum(axis=0, dtype=np.int32)

        return output[:, :n_dim].reshape(batch, rows_per_batch, n_dim)

    def _matmul_tiles(
        self,
        x_tiles: np.ndarray,
        weight_tiles: np.ndarray,
        *,
        input_bits: int,
    ) -> np.ndarray:
        code_base = 1 << input_bits
        signed_offset = 1 << (input_bits - 1)
        encoded_weight = weight_tiles + signed_offset
        input_query = (
            x_tiles[..., None] * code_base + encoded_weight[:, None, :, :]
        )
        zero_query = np.broadcast_to(
            encoded_weight[:, None, :, :], input_query.shape
        )
        query = np.stack([input_query, zero_query], axis=0)
        differential, k_tiles, rows, _, physical_n = query.shape
        query_tensor = torch.from_numpy(query).unsqueeze(-1)
        query_reshaped = query_tensor.reshape(
            differential,
            -1,
            self.instance.physical_k,
            physical_n,
            1,
        )
        iterations = int(query_reshaped.shape[1])
        # This reproduces the recovered native operation order exactly:
        # gather the two mapping branches, reduce physical K with Torch's
        # native reduction, then restore [differential, branch, K-tile, row, N].
        lut = self._torch_luts[input_bits].unsqueeze(0).unsqueeze(2)
        lut_values = torch.gather(
            lut.expand(differential, -1, iterations, -1, -1, -1),
            -1,
            query_reshaped.unsqueeze(1).expand(-1, 2, -1, -1, -1, -1),
        ).sum(-3)
        lut_values = lut_values.reshape(
            differential, 2, k_tiles, rows, physical_n
        )

        if self.noise_scale > 0.0 and np.any(self.instance.noise_mse):
            noise = torch.randn(
                lut_values.shape,
                generator=self._torch_generator,
                dtype=lut_values.dtype,
            )
            noise_scale = torch.as_tensor(
                self.instance.noise_mse, dtype=torch.float32
            ) * float(self.noise_scale)
            lut_values.add_(noise * noise_scale[None, None, None, None, :])

        gain = torch.as_tensor(self.instance.gain, dtype=torch.float32)
        real_lsb = torch.as_tensor(self.instance.real_lsb, dtype=torch.float32)
        offset_error = torch.as_tensor(
            self.instance.offset_error, dtype=torch.float32
        )
        lut_values.mul_(gain[None, None, None, None, :])
        lut_values.div_(real_lsb[None, None, None, None, :])
        lut_values.sub_(offset_error[None, None, None, None, :])
        lut_values.round_()

        offset = torch.as_tensor(self.instance.offset, dtype=torch.float32)
        adc_output = (
            lut_values[:, 0]
            - lut_values[:, 1]
            + offset[None, None, None, :]
        )
        adc_output = torch.clip(
            adc_output, 0, (1 << self.instance.output_precision) - 1
        )
        scaling = torch.as_tensor(
            self.instance.scaling_factor, dtype=torch.float32
        )
        mapping = float(self.instance.mapping_factor(input_bits))
        result = torch.round(
            (adc_output[0] - adc_output[1])
            * scaling[None, None, :]
            / mapping
        )
        return result.to(torch.int32).numpy()

    def metadata(self, input_bits: int = 4) -> dict[str, Any]:
        return {
            "source": self.instance.source,
            "input_bits": int(input_bits),
            "physical_k": self.instance.physical_k,
            "physical_n": self.instance.physical_n,
            "output_precision": self.instance.output_precision,
            "mapping_factor": self.instance.mapping_factor(input_bits),
            "noise_scale": self.noise_scale,
            "row_chunk_size": self.row_chunk_size,
        }


class TorchGazelleTwin:
    """Device-native Torch execution of the recovered Gazelle integer MVM.

    This class has no useful analytical gradient by itself: it accepts integer
    activation/weight codes and returns integer output codes.  The companion
    ``gazelle_twin_qat`` module combines this exact forward path with a
    straight-through surrogate backward.  Keeping the integer kernel separate
    makes the forward contract independently testable on CPU and accelerator
    devices.
    """

    def __init__(
        self,
        instance: GazelleTwinInstance | str | Path,
        *,
        noise_scale: float = 1.0,
        seed: int | None = None,
        row_chunk_size: int = 1024,
        validate_codes: bool = True,
    ) -> None:
        if noise_scale < 0:
            raise ValueError("noise_scale must be nonnegative")
        if row_chunk_size <= 0:
            raise ValueError("row_chunk_size must be positive")
        if not isinstance(instance, GazelleTwinInstance):
            instance = GazelleTwinInstance.from_instance_path(instance)
        instance.validate()
        self.instance = instance
        self.noise_scale = float(noise_scale)
        self.seed = None if seed is None else int(seed)
        self.row_chunk_size = int(row_chunk_size)
        self.validate_codes = bool(validate_codes)
        self._cpu_luts = {
            bits: torch.from_numpy(instance.compressed_lut(bits))
            for bits in SUPPORTED_UNSIGNED_INPUTS.values()
        }
        self._device_tensors: dict[tuple[str, str], torch.Tensor] = {}
        self._generators: dict[str, torch.Generator] = {}

    @torch.no_grad()
    def mvm_codes(
        self,
        x_codes: torch.Tensor,
        weight_codes: torch.Tensor,
        *,
        input_bits: int = 4,
    ) -> torch.Tensor:
        """Return exact Gazelle output codes on the input tensor's device."""

        if input_bits not in SUPPORTED_UNSIGNED_INPUTS.values():
            raise ValueError(f"unsupported input bits: {input_bits}")
        if x_codes.ndim != 3:
            raise ValueError(
                f"input must have shape [B,M,K], got {tuple(x_codes.shape)}"
            )
        if weight_codes.ndim == 2:
            weight_codes = weight_codes.unsqueeze(0)
        if weight_codes.ndim != 3 or weight_codes.shape[0] != 1:
            raise ValueError(
                "weight must have shape [1,K,N], got "
                f"{tuple(weight_codes.shape)}"
            )
        if x_codes.shape[-1] != weight_codes.shape[1]:
            raise ValueError(
                f"input K={x_codes.shape[-1]} does not match "
                f"weight K={weight_codes.shape[1]}"
            )
        if x_codes.device != weight_codes.device:
            raise ValueError("input and weight codes must be on the same device")

        x_integer = _as_integer_tensor(x_codes, name="input")
        weight_integer = _as_integer_tensor(weight_codes, name="weight")
        if self.validate_codes:
            _validate_code_tensors(
                x_integer,
                weight_integer,
                input_bits=input_bits,
            )
        return self._forward_unsigned_torch(
            x_integer,
            weight_integer[0],
            input_bits=input_bits,
        )

    def _forward_unsigned_torch(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        input_bits: int,
    ) -> torch.Tensor:
        batch, rows_per_batch, k_dim = (int(value) for value in x.shape)
        n_dim = int(weight.shape[1])
        k_pad = _round_up(k_dim, self.instance.physical_k)
        n_pad = _round_up(n_dim, self.instance.physical_n)
        flat_rows = batch * rows_per_batch
        device = x.device

        x_padded = torch.zeros(
            (flat_rows, k_pad), dtype=torch.int64, device=device
        )
        x_padded[:, :k_dim] = x.reshape(flat_rows, k_dim)
        weight_padded = torch.zeros(
            (k_pad, n_pad), dtype=torch.int64, device=device
        )
        weight_padded[:k_dim, :n_dim] = weight

        output = torch.zeros((flat_rows, n_pad), dtype=torch.int32, device=device)
        k_tiles = k_pad // self.instance.physical_k
        x_tiles = x_padded.reshape(
            flat_rows, k_tiles, self.instance.physical_k
        ).permute(1, 0, 2)

        for n_start in range(0, n_pad, self.instance.physical_n):
            weight_tile = weight_padded[
                :, n_start : n_start + self.instance.physical_n
            ].reshape(k_tiles, self.instance.physical_k, self.instance.physical_n)
            for row_start in range(0, flat_rows, self.row_chunk_size):
                row_stop = min(row_start + self.row_chunk_size, flat_rows)
                tile_codes = self._matmul_tiles_torch(
                    x_tiles[:, row_start:row_stop],
                    weight_tile,
                    input_bits=input_bits,
                )
                output[
                    row_start:row_stop,
                    n_start : n_start + self.instance.physical_n,
                ] = tile_codes.sum(dim=0, dtype=torch.int32)

        return output[:, :n_dim].reshape(batch, rows_per_batch, n_dim)

    def _matmul_tiles_torch(
        self,
        x_tiles: torch.Tensor,
        weight_tiles: torch.Tensor,
        *,
        input_bits: int,
    ) -> torch.Tensor:
        code_base = 1 << input_bits
        signed_offset = 1 << (input_bits - 1)
        encoded_weight = weight_tiles + signed_offset
        input_query = (
            x_tiles[..., None] * code_base + encoded_weight[:, None, :, :]
        )
        zero_query = encoded_weight[:, None, :, :].expand_as(input_query)
        query = torch.stack([input_query, zero_query], dim=0)
        differential, k_tiles, rows, _, physical_n = query.shape
        query_reshaped = query.unsqueeze(-1).reshape(
            differential,
            -1,
            self.instance.physical_k,
            physical_n,
            1,
        )
        iterations = int(query_reshaped.shape[1])
        lut = self._device_lut(input_bits, x_tiles.device).unsqueeze(0).unsqueeze(2)
        lut_values = torch.gather(
            lut.expand(differential, -1, iterations, -1, -1, -1),
            -1,
            query_reshaped.unsqueeze(1).expand(-1, 2, -1, -1, -1, -1),
        ).sum(-3)
        lut_values = lut_values.reshape(
            differential, 2, k_tiles, rows, physical_n
        )

        if self.noise_scale > 0.0 and bool(np.any(self.instance.noise_mse)):
            noise = torch.randn(
                lut_values.shape,
                generator=self._generator(x_tiles.device),
                dtype=lut_values.dtype,
                device=x_tiles.device,
            )
            noise_mse = self._device_calibration("noise_mse", x_tiles.device)
            lut_values.add_(
                noise
                * noise_mse[None, None, None, None, :]
                * float(self.noise_scale)
            )

        gain = self._device_calibration("gain", x_tiles.device)
        real_lsb = self._device_calibration("real_lsb", x_tiles.device)
        offset_error = self._device_calibration("offset_error", x_tiles.device)
        lut_values.mul_(gain[None, None, None, None, :])
        lut_values.div_(real_lsb[None, None, None, None, :])
        lut_values.sub_(offset_error[None, None, None, None, :])
        lut_values.round_()

        offset = self._device_calibration("offset", x_tiles.device)
        adc_output = (
            lut_values[:, 0]
            - lut_values[:, 1]
            + offset[None, None, None, :]
        )
        adc_output.clamp_(0, (1 << self.instance.output_precision) - 1)
        scaling = self._device_calibration("scaling_factor", x_tiles.device)
        mapping = float(self.instance.mapping_factor(input_bits))
        return torch.round(
            (adc_output[0] - adc_output[1])
            * scaling[None, None, :]
            / mapping
        ).to(torch.int32)

    def _device_lut(self, input_bits: int, device: torch.device) -> torch.Tensor:
        key = (f"lut_uint{input_bits}", str(device))
        if key not in self._device_tensors:
            self._device_tensors[key] = self._cpu_luts[input_bits].to(device=device)
        return self._device_tensors[key]

    def _device_calibration(self, name: str, device: torch.device) -> torch.Tensor:
        key = (name, str(device))
        if key not in self._device_tensors:
            self._device_tensors[key] = torch.as_tensor(
                getattr(self.instance, name), dtype=torch.float32, device=device
            ).reshape(-1)
        return self._device_tensors[key]

    def _generator(self, device: torch.device) -> torch.Generator:
        key = str(device)
        if key not in self._generators:
            generator = torch.Generator(device=device)
            if self.seed is None:
                generator.seed()
            else:
                generator.manual_seed(self.seed)
            self._generators[key] = generator
        return self._generators[key]

    def reset_seed(self, seed: int) -> None:
        """Reset all device-specific stochastic streams deterministically."""

        self.seed = int(seed)
        self._generators.clear()

    def metadata(self, input_bits: int = 4) -> dict[str, Any]:
        return {
            "source": self.instance.source,
            "input_bits": int(input_bits),
            "physical_k": self.instance.physical_k,
            "physical_n": self.instance.physical_n,
            "output_precision": self.instance.output_precision,
            "mapping_factor": self.instance.mapping_factor(input_bits),
            "noise_scale": self.noise_scale,
            "row_chunk_size": self.row_chunk_size,
            "validate_codes": self.validate_codes,
        }


def _load_pickle_array(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    # LTsim's .inst files are trusted local model assets written with pickle.
    with path.open("rb") as handle:
        value = pickle.load(handle)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _as_integer_array(value: Any, *, name: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.integer):
        rounded = np.rint(array)
        if not np.array_equal(array, rounded):
            raise ValueError(f"{name} contains non-integer values")
        array = rounded
    return array.astype(np.int64, copy=False)


def _as_integer_tensor(value: torch.Tensor, *, name: str) -> torch.Tensor:
    detached = value.detach()
    if detached.is_floating_point():
        rounded = torch.round(detached)
        if not torch.equal(detached, rounded):
            raise ValueError(f"{name} contains non-integer values")
        detached = rounded
    return detached.to(dtype=torch.int64)


def _validate_codes(
    x: np.ndarray,
    weight: np.ndarray,
    *,
    input_bits: int,
) -> None:
    input_min = 0
    input_max = (1 << input_bits) - 1
    weight_min = -(1 << (input_bits - 1))
    weight_max = (1 << (input_bits - 1)) - 1
    if x.size and (int(x.min()) < input_min or int(x.max()) > input_max):
        raise ValueError(
            f"uint{input_bits} input codes must lie in [{input_min}, {input_max}]"
        )
    if weight.size and (
        int(weight.min()) < weight_min or int(weight.max()) > weight_max
    ):
        raise ValueError(
            f"signed {input_bits}-bit weight codes must lie in "
            f"[{weight_min}, {weight_max}]"
        )


def _validate_code_tensors(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    input_bits: int,
) -> None:
    input_min = 0
    input_max = (1 << input_bits) - 1
    weight_min = -(1 << (input_bits - 1))
    weight_max = (1 << (input_bits - 1)) - 1
    if x.numel() and (
        int(x.amin().item()) < input_min or int(x.amax().item()) > input_max
    ):
        raise ValueError(
            f"uint{input_bits} input codes must lie in [{input_min}, {input_max}]"
        )
    if weight.numel() and (
        int(weight.amin().item()) < weight_min
        or int(weight.amax().item()) > weight_max
    ):
        raise ValueError(
            f"signed {input_bits}-bit weight codes must lie in "
            f"[{weight_min}, {weight_max}]"
        )


def _validate_precision(native_bits: int, input_bits: int) -> None:
    if native_bits <= 0 or input_bits <= 0 or input_bits > native_bits:
        raise ValueError(
            f"invalid native/input precision pair: {native_bits}/{input_bits}"
        )
    if native_bits % input_bits != 0:
        raise ValueError("native precision must be divisible by input precision")


def _round_up(value: int, multiple: int) -> int:
    return ((int(value) + int(multiple) - 1) // int(multiple)) * int(multiple)
