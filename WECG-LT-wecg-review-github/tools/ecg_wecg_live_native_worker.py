#!/usr/bin/env python3
"""Persistent bs=1, one-shot LTsim worker for the WECG-L3 live demo."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time
import traceback
from typing import Any, Mapping

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from eval_ecg_wecg_sw2_native_gate import CompiledWECG  # noqa: E402
from train_ecg_wecg_arch_grid_fast import WECGGridNet  # noqa: E402
from train_ecg_wecg_grid_strict_qat_fast import (  # noqa: E402
    SPECS,
    strict_forward,
)
from tropsign_lt.ltsim_layers import LTSimMVMRunner  # noqa: E402
from tropsign_lt.runtime import build_simulator  # noqa: E402


WORKER_FORMAT = "wecg_live_native_worker_v1"
RESULT_FORMAT = "wecg_live_native_worker_result_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--worker-dir", type=Path, required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--poll-ms", type=float, default=25.0)
    parser.add_argument("--ltsim-noise-mse-scale", type=float, default=1.0)
    return parser.parse_args()


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def unpack(logit: torch.Tensor, threshold: float) -> tuple[int, float, float]:
    margin = float(logit.float().reshape(-1)[0].item())
    score = float(torch.sigmoid(logit.float()).reshape(-1)[0].item())
    return int(score >= threshold), score, margin


class Worker:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.worker_dir = args.worker_dir.resolve()
        self.requests_dir = self.worker_dir / "requests"
        self.processing_dir = self.worker_dir / "processing"
        self.responses_dir = self.worker_dir / "responses"
        for path in (self.requests_dir, self.processing_dir, self.responses_dir):
            path.mkdir(parents=True, exist_ok=True)
        self.status_path = self.worker_dir / "worker_status.json"
        self.stop_requested = False
        self.jobs_completed = 0
        self.last_job_id: str | None = None
        self.started_at = now_iso()

        torch.set_num_threads(int(args.cpu_threads))
        torch.set_num_interop_threads(min(4, int(args.cpu_threads)))
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != "ecg_wecg_twin_tailrisk_v1":
            raise ValueError("unsupported WECG-L3 checkpoint format")
        variant = str(checkpoint.get("variant"))
        if variant not in SPECS:
            raise ValueError(f"unsupported WECG variant: {variant}")
        widths, fc_width, dilation = SPECS[variant]
        self.model = WECGGridNet(widths, fc_width, dilation).eval()
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.activation_scales = {
            str(name): float(value)
            for name, value in checkpoint["activation_scales"].items()
        }
        self.threshold = float(checkpoint["best_metrics"]["threshold"])

        self.record_ids = tuple(
            line.strip()
            for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if not self.record_ids or len(self.record_ids) != len(set(self.record_ids)):
            raise ValueError("live manifest is empty or contains duplicate records")
        features = np.load(args.features, mmap_mode="r")
        source_ids = tuple(str(value) for value in features["record_ids"])
        lookup = {record_id: index for index, record_id in enumerate(source_ids)}
        try:
            self.feature_indices = tuple(lookup[record_id] for record_id in self.record_ids)
        except KeyError as error:
            raise ValueError(f"live record is absent from WECG feature cache: {error}") from error
        self.feature_values = features["values"]
        self.feature_targets = features["targets"]

        simulator_started = time.perf_counter()
        simulator = build_simulator(
            "ltsim",
            ltsim_noise_mse_scale=float(args.ltsim_noise_mse_scale),
        )
        self.simulator_load_s = time.perf_counter() - simulator_started
        compile_started = time.perf_counter()
        self.compiled = CompiledWECG(
            self.model,
            LTSimMVMRunner(simulator, input_bits=4),
            self.activation_scales,
        )
        self.compile_s = time.perf_counter() - compile_started

        warmup_started = time.perf_counter()
        with torch.no_grad():
            self.compiled(torch.zeros((1, 5, 128), dtype=torch.float32))
        self.warmup_s = time.perf_counter() - warmup_started

    def status(self, state: str = "ready", **extra: Any) -> dict[str, Any]:
        cache_shapes = [
            [int(cache.in_dim) + 1, int(cache.out_dim)]
            for cache in (*self.compiled.conv_caches, self.compiled.fc_cache, self.compiled.out_cache)
        ]
        return {
            "format": WORKER_FORMAT,
            "workerId": self.args.worker_id,
            "state": state,
            "ready": state == "ready",
            "modelResident": state in {"ready", "running"},
            "modelName": "WECG-L3",
            "batchSize": 1,
            "nativeShotsPerPatient": 1,
            "recordsAvailable": len(self.record_ids),
            "jobsCompleted": self.jobs_completed,
            "lastJobId": self.last_job_id,
            "startedAt": self.started_at,
            "heartbeatAt": now_iso(),
            "hostname": socket.gethostname(),
            "processId": os.getpid(),
            "torchThreads": torch.get_num_threads(),
            "simulatorLoadS": self.simulator_load_s,
            "compileS": self.compile_s,
            "warmupS": self.warmup_s,
            "cacheShapes": cache_shapes,
            **extra,
        }

    def write_status(self, state: str = "ready", **extra: Any) -> None:
        write_json_atomic(self.status_path, self.status(state, **extra))

    def process(self, request: Mapping[str, Any]) -> dict[str, Any]:
        job_id = str(request["jobId"])
        index = int(request["index"])
        if not 0 <= index < len(self.record_ids):
            raise IndexError(f"record index {index} is outside the live manifest")
        record_id = self.record_ids[index]
        if request.get("recordId") != record_id:
            raise ValueError("live worker request record identity mismatch")
        feature_index = self.feature_indices[index]
        value = torch.from_numpy(
            np.asarray(self.feature_values[feature_index], dtype=np.float32).copy()
        ).unsqueeze(0)
        target = int(self.feature_targets[feature_index])
        with torch.no_grad():
            strict_logit = strict_forward(
                self.model, value, self.activation_scales
            ).cpu()
        started = time.perf_counter()
        with torch.no_grad():
            observed_logit = self.compiled(value).cpu()
        elapsed_s = time.perf_counter() - started
        strict_prediction, strict_score, strict_margin = unpack(
            strict_logit, self.threshold
        )
        observed_prediction, observed_score, observed_margin = unpack(
            observed_logit, self.threshold
        )
        return {
            "format": RESULT_FORMAT,
            "workerId": self.args.worker_id,
            "jobId": job_id,
            "sampleIndex": index,
            "recordId": record_id,
            "target": target,
            "strictPrediction": strict_prediction,
            "strictScore": strict_score,
            "strictMargin": strict_margin,
            "strictCorrect": strict_prediction == target,
            "observedPrediction": observed_prediction,
            "observedScore": observed_score,
            "observedMargin": observed_margin,
            "observedCorrect": observed_prediction == target,
            "predictionAgreement": strict_prediction == observed_prediction,
            "elapsedS": elapsed_s,
            "completedAt": now_iso(),
        }

    def serve(self) -> int:
        self.write_status("ready")
        last_heartbeat = time.monotonic()
        poll_s = max(0.005, float(self.args.poll_ms) / 1000.0)
        while not self.stop_requested:
            requests = sorted(self.requests_dir.glob("*.json"))
            if not requests:
                if time.monotonic() - last_heartbeat >= 1.0:
                    self.write_status("ready")
                    last_heartbeat = time.monotonic()
                time.sleep(poll_s)
                continue
            request_path = requests[0]
            claimed_path = self.processing_dir / request_path.name
            try:
                os.replace(request_path, claimed_path)
            except FileNotFoundError:
                continue
            job_id = claimed_path.stem
            self.write_status("running", activeJobId=job_id)
            try:
                request = json.loads(claimed_path.read_text(encoding="utf-8"))
                result = self.process(request)
                write_json_atomic(self.responses_dir / f"{job_id}.json", result)
                self.jobs_completed += 1
                self.last_job_id = job_id
            except Exception as error:  # keep the worker alive for later requests
                write_json_atomic(
                    self.responses_dir / f"{job_id}.json",
                    {
                        "format": RESULT_FORMAT,
                        "workerId": self.args.worker_id,
                        "jobId": job_id,
                        "error": type(error).__name__,
                        "message": str(error),
                        "traceback": traceback.format_exc(limit=12),
                    },
                )
            finally:
                claimed_path.unlink(missing_ok=True)
                self.write_status("ready")
                last_heartbeat = time.monotonic()
        self.write_status("stopped")
        return 0


def main() -> int:
    args = parse_args()
    if args.cpu_threads <= 0 or args.poll_ms <= 0:
        raise ValueError("cpu threads and poll interval must be positive")
    args.checkpoint = args.checkpoint.resolve()
    args.features = args.features.resolve()
    args.manifest = args.manifest.resolve()
    args.worker_dir = args.worker_dir.resolve()
    args.worker_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.worker_dir / "worker_status.json"
    try:
        worker = Worker(args)
    except Exception as error:
        write_json_atomic(
            status_path,
            {
                "format": WORKER_FORMAT,
                "workerId": args.worker_id,
                "state": "error",
                "ready": False,
                "message": str(error),
                "traceback": traceback.format_exc(limit=16),
                "heartbeatAt": now_iso(),
            },
        )
        raise

    def request_stop(_signum: int, _frame: Any) -> None:
        worker.stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    return worker.serve()


if __name__ == "__main__":
    raise SystemExit(main())
