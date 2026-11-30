from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .gazelle_twin import GazelleTwinSimulator
from .ltsim_layers import LTSimMVMRunner
from .ltsim_noise import LTSimNoiseCalibration
from .metrics import (
    compute_optical_cnn_macs,
    compute_pooled_optical_cnn_macs,
    entropy,
    last_layer_tbi,
    logit_variance,
    macro_tbi,
    per_layer_tbi,
    prediction_disagreement,
    top2_margin,
)
from .model import OpticalCNN, OpticalCNNSpec, PooledOpticalCNN, PooledOpticalCNNSpec


class FakeSimulator:
    """Shape-compatible fake optical backend for deterministic local tests.

    This class intentionally uses NumPy, so adaptive optical inference paths do
    not contain PyTorch matrix multiplication.
    """

    def __call__(self, x, w, inputType: str = "uint4"):
        if inputType not in {"uint2", "uint4", "uint8"}:
            raise ValueError(f"fake backend only supports uint2/uint4/uint8, got {inputType}")
        x_np = np.asarray(x, dtype=np.float32)
        w_np = np.asarray(w, dtype=np.float32)
        return np.matmul(x_np, w_np).astype(np.int32, copy=False)


def load_model(checkpoint: str | Path) -> torch.nn.Module:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "opticalcnn_s")
    spec_kwargs = ckpt.get("spec", {})
    if arch == "pooled_bn":
        spec = PooledOpticalCNNSpec(**{k: v for k, v in spec_kwargs.items() if k in PooledOpticalCNNSpec.__annotations__})
        model: torch.nn.Module = PooledOpticalCNN(spec)
    elif arch == "opticalcnn_s":
        spec = OpticalCNNSpec(**{k: v for k, v in spec_kwargs.items() if k in OpticalCNNSpec.__annotations__})
        model = OpticalCNN(spec)
    else:
        raise ValueError(f"unknown checkpoint arch: {arch}")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def default_ltsim_instance_path() -> Path:
    import os

    relative = Path(
        "models/gazelle/"
        "8X2_8a8w12o_dacenob7.5_power0.015_noise9e-11_10mclock_mean-1.49_std5.31"
    )
    try:
        import osimulator  # type: ignore

        osim_path = Path(os.path.dirname(os.path.abspath(osimulator.__file__)))
        return osim_path / relative
    except ModuleNotFoundError:
        bundled = (
            Path(__file__).resolve().parents[1]
            / "app/local/miniconda/envs/moca_llm/lib/python3.9/site-packages/osimulator"
            / relative
        )
        if bundled.is_dir():
            return bundled
        raise


def load_ltsim_backend(*, noise_mse_scale: float = 1.0) -> Any:
    import entrance  # type: ignore

    if noise_mse_scale < 0:
        raise ValueError("noise_mse_scale must be nonnegative")
    model = entrance.load_approach_model(
        device_id="cpu",
        gpu_arch_type="",
        instances_path=str(default_ltsim_instance_path()),
    )
    scale_ltsim_noise_mse(model, noise_mse_scale)
    return model


def scale_ltsim_noise_mse(model: Any, scale: float) -> None:
    if scale < 0:
        raise ValueError("noise_mse scale must be nonnegative")
    if scale == 1.0:
        return
    if not hasattr(model, "noise_mse"):
        raise AttributeError("LTsim model does not expose noise_mse")
    noise_mse = getattr(model, "noise_mse")
    if hasattr(noise_mse, "copy_"):
        with torch.no_grad():
            if scale == 0.0:
                noise_mse.zero_()
            else:
                noise_mse.copy_(noise_mse * float(scale))
        return
    if isinstance(noise_mse, np.ndarray):
        noise_mse *= float(scale)
        return
    raise TypeError(f"unsupported noise_mse object type: {type(noise_mse)!r}")


def load_default_ltsim_noise_calibration() -> LTSimNoiseCalibration:
    return LTSimNoiseCalibration.from_instance_path(default_ltsim_instance_path())


def build_simulator(backend: str, *, ltsim_noise_mse_scale: float = 1.0) -> Any:
    if backend == "fake":
        return FakeSimulator()
    if backend == "ltsim":
        return load_ltsim_backend(noise_mse_scale=ltsim_noise_mse_scale)
    if backend == "twin":
        return GazelleTwinSimulator(
            default_ltsim_instance_path(),
            noise_scale=ltsim_noise_mse_scale,
        )
    raise ValueError(f"unsupported backend: {backend}")


def optical_macs_for_model(model: torch.nn.Module):
    if isinstance(model, PooledOpticalCNN):
        return compute_pooled_optical_cnn_macs(model.spec)
    if isinstance(model, OpticalCNN):
        return compute_optical_cnn_macs(model.spec)
    raise TypeError(f"unsupported model type: {type(model)!r}")


def layer_mask_stacks(masks_by_shot: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    if not masks_by_shot:
        return []
    n_layers = len(masks_by_shot[0])
    stacks: list[torch.Tensor] = []
    for layer_idx in range(n_layers):
        stacks.append(torch.stack([shot[layer_idx].detach().cpu() for shot in masks_by_shot], dim=0))
    return stacks


def preact_layer_stats(preacts_by_shot: list[list[torch.Tensor]], layer_names: list[str]) -> list[dict[str, float | str]]:
    stats: list[dict[str, float | str]] = []
    if not preacts_by_shot:
        return stats
    for layer_idx, name in enumerate(layer_names):
        values = torch.stack([shot[layer_idx].detach().cpu().to(torch.float32) for shot in preacts_by_shot], dim=0)
        stats.append(
            {
                "layer": name,
                "mean": float(values.mean().item()),
                "std": float(values.std(unbiased=False).item()),
                "min": float(values.min().item()),
                "max": float(values.max().item()),
            }
        )
    return stats


def run_optical_shots(
    model: torch.nn.Module,
    x: torch.Tensor,
    runner: LTSimMVMRunner,
    *,
    shots: int,
    collect_preacts: bool = True,
) -> dict[str, object]:
    if shots <= 0:
        raise ValueError("shots must be positive")
    logits_by_shot: list[torch.Tensor] = []
    masks_by_shot: list[list[torch.Tensor]] = []
    preacts_by_shot: list[list[torch.Tensor]] = []
    layer_names: list[str] = []
    with torch.no_grad():
        for _ in range(shots):
            if collect_preacts:
                out = model.forward_ltsim(x, runner, return_preacts=True)
                if not isinstance(out, dict):
                    raise TypeError("forward_ltsim(return_preacts=True) must return a dict")
                logits_by_shot.append(out["logits"].detach().cpu())  # type: ignore[index, union-attr]
                masks_by_shot.append([m.detach().cpu() for m in out["masks"]])  # type: ignore[index, union-attr]
                preacts_by_shot.append([p.detach().cpu() for p in out["preacts"]])  # type: ignore[index, union-attr]
                layer_names = [str(name) for name in out["layer_names"]]  # type: ignore[index]
            else:
                logits = model.forward_ltsim(x, runner, collect_relu_masks=False)
                if not isinstance(logits, torch.Tensor):
                    raise TypeError("forward_ltsim must return logits tensor")
                logits_by_shot.append(logits.detach().cpu())
    per_shot_logits = torch.stack(logits_by_shot, dim=0).to(torch.float32)
    mean_logits = per_shot_logits.mean(dim=0)
    probs = torch.softmax(mean_logits, dim=1)
    confidence, pred = probs.max(dim=1)
    mask_stacks = layer_mask_stacks(masks_by_shot)
    macro = macro_tbi(mask_stacks) if mask_stacks else torch.zeros(mean_logits.shape[0])
    last = last_layer_tbi(mask_stacks) if mask_stacks else torch.zeros(mean_logits.shape[0])
    layer_values = [float(per_layer_tbi(stack).reshape(-1)[0].item()) for stack in mask_stacks]
    return {
        "per_shot_logits": per_shot_logits,
        "mean_logits": mean_logits,
        "pred": pred,
        "confidence": confidence,
        "top2_margin": top2_margin(mean_logits),
        "entropy": entropy(mean_logits),
        "pred_disagreement": prediction_disagreement(per_shot_logits),
        "logit_variance": logit_variance(per_shot_logits),
        "tbi_macro": macro,
        "tbi_last": last,
        "tbi_by_layer": layer_values,
        "mask_stacks": mask_stacks,
        "preact_stats": preact_layer_stats(preacts_by_shot, layer_names),
        "layer_names": layer_names,
    }


def load_code_noise_sigma(noise_fit_json: str | Path, *, input_bits: int, quantile: str = "mean") -> float:
    import json

    payload = json.loads(Path(noise_fit_json).read_text(encoding="utf-8"))
    key = f"uint{int(input_bits)}"
    try:
        stats = payload["summary"]["by_input_type"][key]["output_code_std"]
    except KeyError as exc:
        raise KeyError(f"noise fit JSON does not contain {key} output_code_std") from exc
    if quantile not in stats:
        raise KeyError(f"noise fit JSON does not contain output_code_std.{quantile}")
    return float(stats[quantile])
