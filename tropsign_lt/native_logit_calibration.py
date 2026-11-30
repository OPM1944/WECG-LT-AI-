"""Label-free elementwise calibration from native LTsim logits to strict logits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


METHODS = ("identity", "mean_bias", "median_bias", "per_class_affine")


@dataclass(frozen=True)
class LogitCalibration:
    method: str
    gain: Tensor
    bias: Tensor


def _validate_pairs(native: Tensor, reference: Tensor) -> tuple[Tensor, Tensor]:
    native = native.detach().to(torch.float64)
    reference = reference.detach().to(torch.float64)
    if native.ndim != 2 or native.shape != reference.shape:
        raise ValueError("native/reference logits must share a two-dimensional shape")
    if native.shape[0] < 2 or native.shape[1] < 2:
        raise ValueError("logit calibration requires at least two samples and classes")
    if not torch.isfinite(native).all() or not torch.isfinite(reference).all():
        raise ValueError("logit calibration received non-finite values")
    return native, reference


def fit_logit_calibration(
    native: Tensor,
    reference: Tensor,
    *,
    method: str,
    gain_minimum: float = 0.5,
    gain_maximum: float = 1.5,
) -> LogitCalibration:
    native, reference = _validate_pairs(native, reference)
    if method not in METHODS:
        raise ValueError(f"unsupported calibration method: {method}")
    classes = native.shape[1]
    gain = torch.ones(classes, dtype=torch.float64)
    bias = torch.zeros(classes, dtype=torch.float64)
    residual = reference - native
    if method == "mean_bias":
        bias = residual.mean(dim=0)
    elif method == "median_bias":
        bias = residual.median(dim=0).values
    elif method == "per_class_affine":
        native_mean = native.mean(dim=0)
        reference_mean = reference.mean(dim=0)
        centered_native = native - native_mean
        centered_reference = reference - reference_mean
        variance = centered_native.square().mean(dim=0)
        covariance = (centered_native * centered_reference).mean(dim=0)
        gain = (covariance / variance.clamp_min(1e-8)).clamp(
            min=float(gain_minimum), max=float(gain_maximum)
        )
        bias = reference_mean - gain * native_mean
    return LogitCalibration(method=method, gain=gain, bias=bias)


def apply_logit_calibration(logits: Tensor, calibration: LogitCalibration) -> Tensor:
    if logits.shape[-1] != calibration.gain.numel():
        raise ValueError("calibration width differs from logit width")
    gain = calibration.gain.to(device=logits.device, dtype=logits.dtype)
    bias = calibration.bias.to(device=logits.device, dtype=logits.dtype)
    return logits * gain + bias


def calibration_metrics(
    native: Tensor,
    reference: Tensor,
    calibration: LogitCalibration,
) -> dict[str, float]:
    native, reference = _validate_pairs(native, reference)
    corrected = apply_logit_calibration(native, calibration)
    delta = corrected - reference
    agreement = (corrected.argmax(dim=1) == reference.argmax(dim=1)).to(torch.float64).mean()
    return {
        "prediction_agreement": float(agreement.item()),
        "mse": float(delta.square().mean().item()),
        "mean_abs": float(delta.abs().mean().item()),
        "max_abs": float(delta.abs().max().item()),
    }


def fit_and_select_calibration(
    fit_native: Tensor,
    fit_reference: Tensor,
    holdout_native: Tensor,
    holdout_reference: Tensor,
    *,
    methods: Sequence[str] = METHODS,
) -> tuple[LogitCalibration, dict[str, dict[str, float]], str]:
    if not methods:
        raise ValueError("at least one calibration method is required")
    records: dict[str, dict[str, float]] = {}
    fitted: dict[str, LogitCalibration] = {}
    complexity = {"identity": 0, "mean_bias": 1, "median_bias": 1, "per_class_affine": 2}
    order = {str(method): index for index, method in enumerate(methods)}
    for method in methods:
        calibration = fit_logit_calibration(fit_native, fit_reference, method=str(method))
        fitted[str(method)] = calibration
        records[str(method)] = calibration_metrics(
            holdout_native, holdout_reference, calibration
        )
    selected_method = max(
        fitted,
        key=lambda name: (
            records[name]["prediction_agreement"],
            -records[name]["mse"],
            -complexity[name],
            -order[name],
        ),
    )
    return fitted[selected_method], records, selected_method


def refit_selected_calibration(
    native: Tensor,
    reference: Tensor,
    *,
    selected_method: str,
) -> LogitCalibration:
    return fit_logit_calibration(native, reference, method=selected_method)


def calibration_from_payload(payload: dict) -> LogitCalibration:
    return LogitCalibration(
        method=str(payload["method"]),
        gain=torch.tensor(payload["gain"], dtype=torch.float64),
        bias=torch.tensor(payload["bias"], dtype=torch.float64),
    )


def calibration_to_payload(calibration: LogitCalibration) -> dict[str, object]:
    return {
        "method": calibration.method,
        "gain": calibration.gain.tolist(),
        "bias": calibration.bias.tolist(),
    }

