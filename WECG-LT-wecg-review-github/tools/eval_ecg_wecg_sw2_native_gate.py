#!/usr/bin/env python3
"""Compiled-fake/native gate for the WECG-SW2-inspired tiny CNN."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from train_ecg_wecg_sw2_inspired_fast import WECGInspiredTiny, read_ids  # noqa: E402
from train_ecg_wecg_sw2_strict_qat_fast import strict_forward  # noqa: E402
from train_ecg_wecg_arch_grid_fast import WECGGridNet  # noqa: E402
from train_ecg_wecg_grid_strict_qat_fast import SPECS, strict_forward as grid_strict_forward  # noqa: E402
from tropsign_lt.ltsim_layers import LTSimMVMRunner, MVMCache  # noqa: E402
from tropsign_lt.runtime import build_simulator  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("fake", "ltsim"), required=True)
    p.add_argument("--features", type=Path, default=ROOT / "outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720/qrs_organized_features.npz")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/rhythmtail_lt/wecg_sw2_strict_qat_20260720/best.pt")
    p.add_argument("--manifest", type=Path, default=ROOT / "outputs/rhythmtail_lt/splits/chapman_validation.txt")
    p.add_argument("--output", type=Path)
    p.add_argument("--stop-after", type=int, default=0)
    p.add_argument("--summary-every", type=int, default=16)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--noise-mse-scale", type=float, default=1.0)
    p.add_argument("--ready-file", type=Path)
    p.add_argument("--start-file", type=Path)
    p.add_argument("--barrier-poll-seconds", type=float, default=0.05)
    return p.parse_args()


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def bias_correction(cache: MVMCache, activation_scale: float) -> torch.Tensor:
    qmax = (1 << cache.input_bits) - 1
    one_code = int(np.clip(np.rint(1.0 / activation_scale), 0, qmax))
    represented_one = float(one_code) * float(activation_scale)
    bias_codes = cache.quant_weight_np[0, cache.in_dim, : cache.out_dim].astype(np.float32)
    scales = cache.weight_scale[: cache.out_dim].astype(np.float32)
    return torch.from_numpy(bias_codes * (1.0 - represented_one) * scales)


class CompiledWECG:
    def __init__(self, model: torch.nn.Module, runner: LTSimMVMRunner, scales: dict[str, float]) -> None:
        self.model = model.eval(); self.runner = runner; self.scales = scales
        convs = list(model.convs) if hasattr(model, "convs") else [model.conv1, model.conv2, model.conv3]
        self.layers = convs
        scale_names = ("input", *(f"conv{index}" for index in range(1, len(convs))))
        self.conv_caches: list[MVMCache] = []
        self.conv_corrections: list[torch.Tensor] = []
        for index, (layer, scale_name) in enumerate(zip(convs, scale_names)):
            weight = layer.weight.detach()
            if index == 0:
                weight = torch.cat([weight, -weight], dim=1)
            matrix = weight.reshape(weight.shape[0], -1).t().contiguous()
            cache = runner.build_cache(matrix, layer.bias.detach(), fold_bias=True)
            self.conv_caches.append(cache)
            self.conv_corrections.append(bias_correction(cache, scales[scale_name]))
        self.fc_cache = runner.build_cache(model.fc.weight.detach().t(), model.fc.bias.detach(), fold_bias=True)
        self.out_cache = runner.build_cache(model.out.weight.detach().t(), model.out.bias.detach(), fold_bias=True)
        self.fc_correction = bias_correction(self.fc_cache, scales["pooled"])
        self.out_correction = bias_correction(self.out_cache, scales["fc"])

    def conv(self, x: torch.Tensor, layer: torch.nn.Conv1d, cache: MVMCache, scale: float, correction: torch.Tensor) -> torch.Tensor:
        kernel = int(layer.kernel_size[0]); stride = int(layer.stride[0]); padding = int(layer.padding[0])
        padded = F.pad(x, (padding, padding))
        patches = padded.unfold(2, kernel, stride).permute(0, 2, 1, 3).reshape(x.shape[0], -1, cache.in_dim)
        value = self.runner.linear_cached(patches, cache, activation_scale=scale)
        value = value + correction.to(value.device).reshape(1, 1, -1)
        return value.transpose(1, 2)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([torch.relu(x), torch.relu(-x)], dim=1)
        for index, (layer, cache, correction) in enumerate(zip(self.layers, self.conv_caches, self.conv_corrections)):
            scale_name = "input" if index == 0 else f"conv{index}"
            x = torch.relu(self.conv(x, layer, cache, self.scales[scale_name], correction))
        x = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
        x = self.runner.linear_cached(x, self.fc_cache, activation_scale=self.scales["pooled"])
        x = torch.relu(x + self.fc_correction.to(x.device).reshape(1, -1))
        x = self.runner.linear_cached(x, self.out_cache, activation_scale=self.scales["fc"])
        return (x + self.out_correction.to(x.device).reshape(1, -1)).squeeze(1)


def classification(targets: list[int], scores: list[float], threshold: float) -> dict[str, float | int]:
    y = np.asarray(targets, dtype=np.int64); p = np.asarray(scores) >= threshold
    tp = int(np.sum(p & (y == 1))); tn = int(np.sum(~p & (y == 0)))
    fp = int(np.sum(p & (y == 0))); fn = int(np.sum(~p & (y == 1)))
    return {
        "samples": len(y), "correct": tp + tn, "accuracy": (tp + tn) / max(len(y), 1),
        "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def main() -> int:
    args = parse_args(); torch.set_num_threads(args.threads)
    if (args.ready_file is None) != (args.start_file is None):
        raise ValueError("--ready-file and --start-file must be supplied together")
    if args.barrier_poll_seconds <= 0:
        raise ValueError("--barrier-poll-seconds must be positive")
    output = args.output or ROOT / f"outputs/rhythmtail_lt/wecg_sw2_strict_qat_20260720/{args.backend}_gate.json"
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    scales = {str(k): float(v) for k, v in checkpoint["activation_scales"].items()}
    threshold = float(checkpoint["best_metrics"]["threshold"])
    variant = checkpoint.get("variant")
    if variant in SPECS:
        widths, fc_width, dilation = SPECS[str(variant)]
        model = WECGGridNet(widths, fc_width, dilation).eval()
        strict_function = grid_strict_forward
    else:
        model = WECGInspiredTiny().eval()
        strict_function = strict_forward
    model.load_state_dict(checkpoint["model"])
    simulator = build_simulator(args.backend, ltsim_noise_mse_scale=args.noise_mse_scale)
    compiled = CompiledWECG(model, LTSimMVMRunner(simulator, input_bits=4), scales)
    data = np.load(args.features); ids = [str(x) for x in data["record_ids"]]
    lookup = {record_id: i for i, record_id in enumerate(ids)}
    selected = read_ids(args.manifest)
    if args.stop_after:
        selected = selected[: args.stop_after]
    if not selected:
        raise ValueError("evaluation manifest is empty")

    # A full-pool worker announces READY only after LTsim, the model and all
    # MVM caches have been built and one shape-correct synthetic pass has
    # completed.  No test record is consumed before the orchestrator releases
    # the shared GO file.
    if args.ready_file is not None and args.start_file is not None:
        sample_shape = tuple(int(value) for value in data["values"].shape[1:])
        warmed_at = time.perf_counter()
        compiled(torch.zeros((1, *sample_shape), dtype=torch.float32))
        warmup_s = time.perf_counter() - warmed_at
        write_json_atomic(
            args.ready_file,
            {
                "format": "wecg_ltsim_pool_worker_ready_v1",
                "pid": os.getpid(),
                "backend": args.backend,
                "threads": int(args.threads),
                "warmupS": warmup_s,
                "readyAtNs": time.time_ns(),
            },
        )
        print(
            json.dumps(
                {
                    "event": "worker_ready",
                    "backend": args.backend,
                    "threads": int(args.threads),
                    "warmup_s": warmup_s,
                }
            ),
            flush=True,
        )
        while not args.start_file.is_file():
            time.sleep(args.barrier_poll_seconds)

    targets: list[int] = []; strict_scores: list[float] = []; observed_scores: list[float] = []
    records: list[dict[str, object]] = []
    elapsed: list[float] = []; agreements = 0
    for count, record_id in enumerate(selected, 1):
        index = lookup[record_id]
        x = torch.from_numpy(data["values"][index]).float().unsqueeze(0)
        target = int(data["targets"][index])
        with torch.no_grad():
            strict_score = float(torch.sigmoid(strict_function(model, x, scales))[0])
        started = time.perf_counter(); observed = compiled(x); elapsed.append(time.perf_counter() - started)
        observed_score = float(torch.sigmoid(observed)[0])
        targets.append(target); strict_scores.append(strict_score); observed_scores.append(observed_score)
        agreements += int((strict_score >= threshold) == (observed_score >= threshold))
        strict_prediction = int(strict_score >= threshold)
        observed_prediction = int(observed_score >= threshold)
        records.append({
            "record_id": record_id,
            "target": target,
            "strict_score": strict_score,
            "observed_score": observed_score,
            "strict_prediction": strict_prediction,
            "observed_prediction": observed_prediction,
            "strict_correct": bool(strict_prediction == target),
            "observed_correct": bool(observed_prediction == target),
        })
        if count == 1 or count % args.summary_every == 0 or count == len(selected):
            print(json.dumps({
                "backend": args.backend, "completed": count, "expected": len(selected),
                "strict_accuracy": classification(targets, strict_scores, threshold)["accuracy"],
                "observed_accuracy": classification(targets, observed_scores, threshold)["accuracy"],
                "agreement": agreements / count, "mean_wall_s": sum(elapsed) / count,
                "finished_at_ns": time.time_ns(),
                "last_record": {
                    "record_id": record_id,
                    "strict_score": strict_score,
                    "strict_prediction": strict_prediction,
                    "observed_score": observed_score,
                    "observed_prediction": observed_prediction,
                    "prediction_agreement": bool(strict_prediction == observed_prediction),
                    "elapsed_s": elapsed[-1],
                },
            }), flush=True)
    result = {
        "format": "ecg_wecg_sw2_compiled_gate_v1", "backend": args.backend,
        "native_ltsim": args.backend == "ltsim", "batch_size": 1,
        "threshold": threshold, "noise_mse_scale": args.noise_mse_scale,
        "strict": classification(targets, strict_scores, threshold),
        "observed": classification(targets, observed_scores, threshold),
        "prediction_agreement": agreements / max(len(targets), 1),
        "logit_probability_mse": float(np.mean((np.asarray(strict_scores) - np.asarray(observed_scores)) ** 2)),
        "mean_wall_s": sum(elapsed) / max(len(elapsed), 1),
        "elapsed_s": sum(elapsed),
        "records": records,
        "claim_boundary": "validation native gate" if args.backend == "ltsim" else "compiled-fake parity gate",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
