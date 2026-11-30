#!/usr/bin/env python3
"""Run a fresh WECG-L3 full-test replay as independent bs=1 workers.

This is a turnaround-only orchestrator for the on-site frontend.  Every child
process evaluates one record at a time and uses one native LTsim shot.  The
process count is never reported as model latency or as a larger batch size.
With ``--prewarm``, every child waits behind a READY/GO barrier after loading
LTsim, the model and its MVM caches, so the operator can release the complete
pool from the frontend without paying cold-start cost inside the replay.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
STATUS_FORMAT = "wecg_live_full_parallel_status_v1"
RESULT_FORMAT = "wecg_live_full_parallel_result_v1"
TEAM_ID = "CICC1000947"
GAZELLE_LATENCY_BS1_S = 0.18102044


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--docker-image", default="ltsim:ccic")
    parser.add_argument("--processes", type=int, default=32)
    parser.add_argument("--threads-per-process", type=int, default=1)
    parser.add_argument("--noise-mse-scale", type=float, default=1.0)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--poll-seconds", type=float, default=0.4)
    parser.add_argument("--prewarm", action="store_true")
    return parser.parse_args()


def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_ids(path: Path) -> list[str]:
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"manifest is empty or contains duplicate IDs: {path}")
    return values


def relative_to_repo(path: Path, repo_root: Path) -> Path:
    try:
        return path.resolve().relative_to(repo_root)
    except ValueError as error:
        raise ValueError(f"path must lie inside repository: {path}") from error


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classification(records: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    tp = tn = fp = fn = 0
    for row in records:
        target = int(row["target"])
        prediction = int(row[f"{prefix}_prediction"])
        if target == prediction == 1:
            tp += 1
        elif target == prediction == 0:
            tn += 1
        elif target == 0 and prediction == 1:
            fp += 1
        elif target == 1 and prediction == 0:
            fn += 1
        else:
            raise ValueError("targets and predictions must be binary")
    samples = tp + tn + fp + fn
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    positive_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    negative_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
    return {
        "samples": samples,
        "correct": tp + tn,
        "accuracy": (tp + tn) / max(samples, 1),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balancedAccuracy": (sensitivity + specificity) / 2,
        "macroF1": (positive_f1 + negative_f1) / 2,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def last_progress(log_path: Path) -> dict[str, Any] | None:
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return None
    for line in reversed(lines):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "completed" in payload and "expected" in payload:
            return payload
    return None


def public_worker_state(
    *,
    index: int,
    expected: int,
    process: subprocess.Popen[str] | None,
    log_path: Path,
    output_path: Path,
    container_name: str,
    global_indices: dict[str, int],
    ready_path: Path | None = None,
    start_released: bool = True,
) -> dict[str, Any]:
    progress = last_progress(log_path) or {}
    completed = min(expected, max(0, int(progress.get("completed", 0))))
    state = "starting"
    return_code = process.poll() if process is not None else None
    ready = bool(ready_path and ready_path.is_file())
    if output_path.is_file():
        try:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            completed = len(payload.get("records") or [])
            state = "complete" if completed == expected else "error"
        except (OSError, json.JSONDecodeError):
            state = "error"
    elif return_code is None and completed:
        state = "running"
    elif return_code is None and ready:
        state = "running" if start_released else "ready"
    elif return_code is not None:
        state = "error"
    result = {
        "worker": index,
        "state": state,
        "completed": completed,
        "expected": expected,
        "returnCode": return_code,
        "containerName": container_name,
        "ready": ready,
    }
    last = progress.get("last_record")
    if isinstance(last, dict):
        record_id = str(last.get("record_id") or "")
        sample_index = global_indices.get(record_id)
        if sample_index is not None:
            result["lastRecord"] = {
                "sampleIndex": sample_index,
                "recordId": record_id,
                "strictScore": float(last["strict_score"]),
                "strictPrediction": int(last["strict_prediction"]),
                "observedScore": float(last["observed_score"]),
                "observedPrediction": int(last["observed_prediction"]),
                "predictionAgreement": bool(last["prediction_agreement"]),
                "elapsedS": float(last["elapsed_s"]),
                "finishedAtNs": int(progress.get("finished_at_ns", 0)),
                "worker": index,
            }
    return result


def build_status(
    *,
    state: str,
    run_id: str,
    run_dir: Path,
    expected: int,
    processes: int,
    threads_per_process: int,
    workers: list[dict[str, Any]],
    started_at: str,
    started_clock: float,
    message: str = "",
    summary: dict[str, Any] | None = None,
    start_released: bool = True,
) -> dict[str, Any]:
    completed = min(expected, sum(int(worker["completed"]) for worker in workers))
    ready_workers = sum(bool(worker.get("ready")) for worker in workers)
    recent_records = sorted(
        [worker["lastRecord"] for worker in workers if worker.get("lastRecord")],
        key=lambda row: int(row.get("finishedAtNs", 0)),
    )
    return {
        "format": STATUS_FORMAT,
        "teamRegistrationId": TEAM_ID,
        "state": state,
        "message": message,
        "runId": run_id,
        "runDirectory": str(run_dir),
        "startedAt": started_at,
        "updatedAt": iso_now(),
        "elapsedWallS": max(0.0, time.perf_counter() - started_clock),
        "completed": completed,
        "expected": expected,
        "progress": completed / max(expected, 1),
        "readyWorkers": ready_workers,
        "workerCount": len(workers),
        "poolReady": bool(workers) and ready_workers == len(workers),
        "startReleased": start_released,
        "processParallelism": processes,
        "threadsPerProcess": threads_per_process,
        "totalHostThreads": processes * threads_per_process,
        "batchSize": 1,
        "nativeShotsPerRecord": 1,
        "turnaroundOnly": True,
        "gazelleLatencyBs1S": GAZELLE_LATENCY_BS1_S,
        "workers": workers,
        "recentRecords": recent_records[-32:],
        "latestRecord": recent_records[-1] if recent_records else None,
        "summary": summary,
        "claimBoundary": (
            f"{processes}x{threads_per_process} is full-dataset turnaround "
            "parallelism. Every record remains "
            "an independent batch_size=1, one-shot LTsim inference; scored latency "
            "is gazelle_latency(bs=1), not aggregate wall time."
        ),
    }


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    checkpoint = args.checkpoint.resolve()
    features = args.features.resolve()
    manifest = args.manifest.resolve()
    run_dir = args.run_dir.resolve()
    if args.processes <= 0 or args.threads_per_process <= 0:
        raise ValueError("process and thread counts must be positive")
    if args.poll_seconds <= 0:
        raise ValueError("poll interval must be positive")
    if not os.environ.get("LTSIM_AUTH_CODE"):
        raise RuntimeError("LTSIM_AUTH_CODE is not exported")
    for path in (checkpoint, features, manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    relative_to_repo(run_dir, repo_root)
    checkpoint_rel = relative_to_repo(checkpoint, repo_root)
    features_rel = relative_to_repo(features, repo_root)
    bitanswer = repo_root / "app/workspace/bitanswer"
    if not (bitanswer / "lt-simulator__LicenseManager64").is_file():
        raise FileNotFoundError("LTsim license manager is unavailable")

    selected = read_ids(manifest)
    if args.stop_after:
        selected = selected[: args.stop_after]
    if not selected:
        raise ValueError("full-run selection is empty")
    global_indices = {record_id: index for index, record_id in enumerate(selected)}
    worker_count = min(args.processes, len(selected))
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_dir = run_dir / "manifests"
    manifest_dir.mkdir()
    output_dir = run_dir / "shards"
    output_dir.mkdir()
    log_dir = run_dir / "logs"
    log_dir.mkdir()
    ready_dir = run_dir / "ready"
    ready_dir.mkdir()
    control_dir = run_dir / "control"
    control_dir.mkdir()
    start_signal = control_dir / "start.signal"
    if not args.prewarm:
        start_signal.touch()
    status_path = run_dir / "status.json"
    run_id = run_dir.name
    started_at = iso_now()
    started_clock = time.perf_counter()

    shards = [selected[index::worker_count] for index in range(worker_count)]
    manifest_paths: list[Path] = []
    output_paths: list[Path] = []
    log_paths: list[Path] = []
    ready_paths: list[Path] = []
    container_names: list[str] = []
    for index, shard_ids in enumerate(shards):
        shard_manifest = manifest_dir / f"shard_{index:02d}.txt"
        shard_manifest.write_text("\n".join(shard_ids) + "\n", encoding="utf-8")
        manifest_paths.append(shard_manifest)
        output_paths.append(output_dir / f"shard_{index:02d}.json")
        log_paths.append(log_dir / f"shard_{index:02d}.log")
        ready_paths.append(ready_dir / f"worker_{index:02d}.json")
        container_names.append(f"cicc1000947-wecg-full-{run_id[-8:]}-{index:02d}")

    stop_requested = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    children: list[subprocess.Popen[str]] = []
    log_streams: list[Any] = []
    initial_workers = [
        {
            "worker": index,
            "state": "prewarming" if args.prewarm else "starting",
            "completed": 0,
            "expected": len(shards[index]),
            "returnCode": None,
            "containerName": container_names[index],
            "ready": False,
        }
        for index in range(worker_count)
    ]
    write_json_atomic(
        status_path,
        build_status(
            state="prewarming" if args.prewarm else "starting",
            run_id=run_id,
            run_dir=run_dir.relative_to(repo_root),
            expected=len(selected),
            processes=worker_count,
            threads_per_process=args.threads_per_process,
            workers=initial_workers,
            started_at=started_at,
            started_clock=started_clock,
            message=(
                "Launching and prewarming independent LTsim workers"
                if args.prewarm
                else "Launching independent LTsim workers"
            ),
            start_released=not args.prewarm,
        ),
    )

    try:
        for index in range(worker_count):
            manifest_rel = relative_to_repo(manifest_paths[index], repo_root)
            output_rel = relative_to_repo(output_paths[index], repo_root)
            ready_rel = relative_to_repo(ready_paths[index], repo_root)
            start_signal_rel = relative_to_repo(start_signal, repo_root)
            inner = "\n".join(
                [
                    "set -euo pipefail",
                    '/bitanswer/lt-simulator__LicenseManager64 -a "$LTSIM_AUTH_CODE" -root /bitanswer >/dev/null',
                    "unset LTSIM_AUTH_CODE",
                    "export HOME=/bitanswer",
                    "export LD_LIBRARY_PATH=/usr/lib:/local/miniconda/envs/moca_llm/lib",
                    "cd /workspace",
                    "exec "
                    + " ".join(
                        shlex.quote(value)
                        for value in [
                            "/local/miniconda/envs/moca_llm/bin/python",
                            "tools/eval_ecg_wecg_sw2_native_gate.py",
                            "--backend",
                            "ltsim",
                            "--checkpoint",
                            str(checkpoint_rel),
                            "--features",
                            str(features_rel),
                            "--manifest",
                            str(manifest_rel),
                            "--output",
                            str(output_rel),
                            "--threads",
                            str(args.threads_per_process),
                            "--noise-mse-scale",
                            str(args.noise_mse_scale),
                            "--summary-every",
                            "1",
                            "--ready-file",
                            str(ready_rel),
                            "--start-file",
                            str(start_signal_rel),
                        ]
                    ),
                ]
            )
            command = [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--name",
                container_names[index],
            ]
            for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                command.extend(["-e", f"{variable}={args.threads_per_process}"])
            command.extend(
                [
                    "-e",
                    "LTSIM_AUTH_CODE",
                    "-v",
                    f"{repo_root}:/workspace",
                    "-v",
                    f"{bitanswer}:/bitanswer",
                    args.docker_image,
                    "bash",
                    "-lc",
                    inner,
                ]
            )
            stream = log_paths[index].open("w", encoding="utf-8")
            log_streams.append(stream)
            children.append(
                subprocess.Popen(
                    command,
                    cwd=repo_root,
                    env=os.environ.copy(),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            )

        while True:
            start_released = start_signal.is_file()
            workers = [
                public_worker_state(
                    index=index,
                    expected=len(shards[index]),
                    process=children[index],
                    log_path=log_paths[index],
                    output_path=output_paths[index],
                    container_name=container_names[index],
                    global_indices=global_indices,
                    ready_path=ready_paths[index],
                    start_released=start_released,
                )
                for index in range(worker_count)
            ]
            if stop_requested:
                write_json_atomic(
                    status_path,
                    build_status(
                        state="stopping",
                        run_id=run_id,
                        run_dir=run_dir.relative_to(repo_root),
                        expected=len(selected),
                        processes=worker_count,
                        threads_per_process=args.threads_per_process,
                        workers=workers,
                        started_at=started_at,
                        started_clock=started_clock,
                        message="Stop requested; removing full-run containers",
                        start_released=start_released,
                    ),
                )
                break
            if any(worker["state"] == "error" for worker in workers):
                write_json_atomic(
                    status_path,
                    build_status(
                        state="error",
                        run_id=run_id,
                        run_dir=run_dir.relative_to(repo_root),
                        expected=len(selected),
                        processes=worker_count,
                        threads_per_process=args.threads_per_process,
                        workers=workers,
                        started_at=started_at,
                        started_clock=started_clock,
                        message="At least one LTsim shard failed; inspect per-shard logs",
                        start_released=start_released,
                    ),
                )
                return 1
            if all(worker["state"] == "complete" for worker in workers):
                break
            if not start_released:
                pool_ready = all(worker.get("ready") for worker in workers)
                write_json_atomic(
                    status_path,
                    build_status(
                        state="ready" if pool_ready else "prewarming",
                        run_id=run_id,
                        run_dir=run_dir.relative_to(repo_root),
                        expected=len(selected),
                        processes=worker_count,
                        threads_per_process=args.threads_per_process,
                        workers=workers,
                        started_at=started_at,
                        started_clock=started_clock,
                        message=(
                            "All LTsim workers are READY; waiting for operator GO"
                            if pool_ready
                            else "LTsim workers are loading models and MVM caches"
                        ),
                        start_released=False,
                    ),
                )
                time.sleep(args.poll_seconds)
                continue
            state = "running" if any(worker["completed"] for worker in workers) else "starting"
            write_json_atomic(
                status_path,
                build_status(
                    state=state,
                    run_id=run_id,
                    run_dir=run_dir.relative_to(repo_root),
                    expected=len(selected),
                    processes=worker_count,
                    threads_per_process=args.threads_per_process,
                    workers=workers,
                    started_at=started_at,
                    started_clock=started_clock,
                    message="Fresh native full-test replay is running",
                    start_released=True,
                ),
            )
            time.sleep(args.poll_seconds)

        if stop_requested:
            workers = [
                public_worker_state(
                    index=index,
                    expected=len(shards[index]),
                    process=children[index],
                    log_path=log_paths[index],
                    output_path=output_paths[index],
                    container_name=container_names[index],
                    global_indices=global_indices,
                    ready_path=ready_paths[index],
                    start_released=start_signal.is_file(),
                )
                for index in range(worker_count)
            ]
            write_json_atomic(
                status_path,
                build_status(
                    state="cancelled",
                    run_id=run_id,
                    run_dir=run_dir.relative_to(repo_root),
                    expected=len(selected),
                    processes=worker_count,
                    threads_per_process=args.threads_per_process,
                    workers=workers,
                    started_at=started_at,
                    started_clock=started_clock,
                    message="Full native run was cancelled by the operator",
                    start_released=start_signal.is_file(),
                ),
            )
            return 130

        payloads = [json.loads(path.read_text(encoding="utf-8")) for path in output_paths]
        by_id: dict[str, dict[str, Any]] = {}
        for index, payload in enumerate(payloads):
            if payload.get("format") != "ecg_wecg_sw2_compiled_gate_v1" or payload.get("backend") != "ltsim":
                raise ValueError(f"unsupported shard output: {output_paths[index]}")
            records = payload.get("records") or []
            expected_ids = shards[index]
            if [str(row.get("record_id")) for row in records] != expected_ids:
                raise ValueError(f"shard identity/order mismatch: {output_paths[index]}")
            for row in records:
                record_id = str(row["record_id"])
                if record_id in by_id:
                    raise ValueError(f"duplicate native record: {record_id}")
                by_id[record_id] = row
        if set(by_id) != set(selected):
            raise ValueError("combined native records do not match the selected manifest")
        records = [{**by_id[record_id], "sample_index": index} for index, record_id in enumerate(selected)]
        strict = classification(records, "strict")
        observed = classification(records, "observed")
        agreement = sum(
            int(int(row["strict_prediction"]) == int(row["observed_prediction"]))
            for row in records
        ) / len(records)
        private_result = {
            "format": RESULT_FORMAT,
            "teamRegistrationId": TEAM_ID,
            "runId": run_id,
            "createdAt": iso_now(),
            "checkpoint": str(checkpoint_rel),
            "checkpointSha256": sha256(checkpoint),
            "execution": {
                "backend": "ltsim",
                "batchSize": 1,
                "nativeShotsPerRecord": 1,
                "processParallelism": worker_count,
                "threadsPerProcess": args.threads_per_process,
                "turnaroundOnly": True,
            },
            "strict": strict,
            "observed": observed,
            "predictionAgreement": agreement,
            "gazelleLatencyBs1S": GAZELLE_LATENCY_BS1_S,
            "records": records,
        }
        result_path = run_dir / "combined_results.json"
        write_json_atomic(result_path, private_result)
        last = records[-1]
        public_summary = {
            "strict": strict,
            "observed": observed,
            "predictionAgreement": agreement,
            "resultSha256": sha256(result_path),
            "lastRecord": {
                "sampleIndex": int(last["sample_index"]),
                "recordId": str(last["record_id"]),
                "strictPrediction": int(last["strict_prediction"]),
                "strictScore": float(last["strict_score"]),
                "observedPrediction": int(last["observed_prediction"]),
                "observedScore": float(last["observed_score"]),
                "predictionAgreement": bool(
                    int(last["strict_prediction"]) == int(last["observed_prediction"])
                ),
            },
        }
        workers = [
            public_worker_state(
                index=index,
                expected=len(shards[index]),
                process=children[index],
                log_path=log_paths[index],
                output_path=output_paths[index],
                container_name=container_names[index],
                global_indices=global_indices,
                ready_path=ready_paths[index],
                start_released=True,
            )
            for index in range(worker_count)
        ]
        write_json_atomic(
            status_path,
            build_status(
                state="complete",
                run_id=run_id,
                run_dir=run_dir.relative_to(repo_root),
                expected=len(selected),
                processes=worker_count,
                threads_per_process=args.threads_per_process,
                workers=workers,
                started_at=started_at,
                started_clock=started_clock,
                message="Fresh native full-test replay completed",
                summary=public_summary,
                start_released=True,
            ),
        )
        return 0
    except Exception as error:
        workers = [
            public_worker_state(
                index=index,
                expected=len(shards[index]),
                process=children[index] if index < len(children) else None,
                log_path=log_paths[index],
                output_path=output_paths[index],
                container_name=container_names[index],
                global_indices=global_indices,
                ready_path=ready_paths[index],
                start_released=start_signal.is_file(),
            )
            for index in range(worker_count)
        ]
        write_json_atomic(
            status_path,
            build_status(
                state="error",
                run_id=run_id,
                run_dir=run_dir.relative_to(repo_root),
                expected=len(selected),
                processes=worker_count,
                threads_per_process=args.threads_per_process,
                workers=workers,
                started_at=started_at,
                started_clock=started_clock,
                message=f"{type(error).__name__}: {error}",
                start_released=start_signal.is_file(),
            ),
        )
        print(f"full native runner failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 8.0
        for child in children:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                child.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                child.kill()
        for container_name in container_names:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                cwd=repo_root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        for stream in log_streams:
            stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
