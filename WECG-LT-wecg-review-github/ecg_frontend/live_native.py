#!/usr/bin/env python3
"""Opt-in WECG-L3 one-shot native LTsim runner for the on-site ECG demo.

This module deliberately writes into a separate live-session directory.  It
never edits the frozen 1,537-record result stream used by the submission.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from threading import Lock
import time
from typing import Any, Protocol
from uuid import uuid4


EXPECTED_CHECKPOINT_SHA256 = (
    "890c0dedde017dfc10bb0efc315d246ebcd6aaf1b7414df6e393f071ee7796bb"
)


class RecordRepository(Protocol):
    def record_ids(self) -> tuple[str, ...]: ...

    def record(
        self, index: int, *, audit: bool, include_signal: bool = True
    ) -> dict[str, Any]: ...


class LiveNativeBusy(RuntimeError):
    """Raised when another on-site inference is already running."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tail(text: str, limit: int = 12_000) -> str:
    return text if len(text) <= limit else text[-limit:]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


@dataclass(frozen=True)
class LiveNativeConfig:
    repo_root: Path
    checkpoint: Path
    features: Path
    session_root: Path
    python_bin: Path
    docker_image: str = "ltsim:ccic"
    cpu_threads: int = 8
    timeout_s: float = 240.0
    cpuset_cpus: str = ""
    full_processes: int = 32
    full_threads_per_process: int = 1


class LiveNativeRunner:
    """Run one selected Chapman record through the resident WECG-L3 LTsim graph."""

    def __init__(self, config: LiveNativeConfig) -> None:
        self.config = LiveNativeConfig(
            repo_root=config.repo_root.resolve(),
            checkpoint=config.checkpoint.resolve(),
            features=config.features.resolve(),
            session_root=config.session_root.resolve(),
            python_bin=config.python_bin.resolve(),
            docker_image=config.docker_image,
            cpu_threads=int(config.cpu_threads),
            timeout_s=float(config.timeout_s),
            cpuset_cpus=str(config.cpuset_cpus).strip(),
            full_processes=int(config.full_processes),
            full_threads_per_process=int(config.full_threads_per_process),
        )
        if self.config.cpu_threads <= 0:
            raise ValueError("live native cpu_threads must be positive")
        if self.config.timeout_s <= 0:
            raise ValueError("live native timeout must be positive")
        if self.config.full_processes <= 0:
            raise ValueError("full native process count must be positive")
        if self.config.full_threads_per_process <= 0:
            raise ValueError("full native threads per process must be positive")
        try:
            self.config.session_root.relative_to(self.config.repo_root)
        except ValueError as error:
            raise ValueError("live session root must be inside the repository") from error
        self._lock = Lock()
        self._worker_container: str | None = None
        self._worker_dir: Path | None = None
        self._worker_id: str | None = None
        self._full_process: subprocess.Popen[str] | None = None
        self._full_dir: Path | None = None
        self._full_id: str | None = None
        self._full_launch_log: Path | None = None

    def _profile_id(self) -> str:
        paths = (
            self.config.checkpoint,
            self.config.repo_root / "tools/eval_ecg_wecg_sw2_native_gate.py",
            self.config.repo_root / "tools/ecg_wecg_live_native_worker.py",
            self.config.repo_root / "tools/train_ecg_wecg_arch_grid_fast.py",
            self.config.repo_root / "tools/train_ecg_wecg_grid_strict_qat_fast.py",
            self.config.repo_root / "tropsign_lt/ltsim_layers.py",
        )
        digest = hashlib.sha256()
        for path in paths:
            digest.update(path.name.encode("utf-8"))
            digest.update(_sha256(path).encode("ascii"))
        return digest.hexdigest()[:12]

    def _preflight_dir(self, index: int) -> Path:
        return (
            self.config.session_root
            / "preflight"
            / self._profile_id()
            / f"test_{index + 1:04d}"
        )

    @staticmethod
    def _preflight_complete(path: Path) -> bool:
        try:
            summary = json.loads((path / "fake_gate.json").read_text(encoding="utf-8"))
            contract = json.loads(
                (path / "preflight_contract.json").read_text(encoding="utf-8")
            )
        except (FileNotFoundError, json.JSONDecodeError):
            return False
        return bool(
            summary.get("format") == "ecg_wecg_sw2_compiled_gate_v1"
            and summary.get("backend") == "fake"
            and len(summary.get("records") or []) == 1
            and contract.get("checkpointSha256") == EXPECTED_CHECKPOINT_SHA256
        )

    def _preflighted_test_numbers(self) -> list[int]:
        root = self.config.session_root / "preflight" / self._profile_id()
        if not root.is_dir():
            return []
        values: list[int] = []
        for path in root.glob("test_[0-9][0-9][0-9][0-9]"):
            if not self._preflight_complete(path):
                continue
            try:
                values.append(int(path.name.removeprefix("test_")))
            except ValueError:
                continue
        return sorted(values)

    @property
    def busy(self) -> bool:
        acquired = self._lock.acquire(blocking=False)
        if acquired:
            self._lock.release()
            return False
        return True

    @property
    def full_running(self) -> bool:
        return self._full_process is not None and self._full_process.poll() is None

    def full_status(self) -> dict[str, Any]:
        if self._full_dir is None or self._full_id is None:
            return {
                "format": "wecg_live_full_parallel_status_v1",
                "state": "idle",
                "runId": None,
                "completed": 0,
                "expected": 0,
                "readyWorkers": 0,
                "workerCount": self.config.full_processes,
                "poolReady": False,
                "startReleased": False,
                "processParallelism": self.config.full_processes,
                "threadsPerProcess": self.config.full_threads_per_process,
                "batchSize": 1,
                "nativeShotsPerRecord": 1,
                "turnaroundOnly": True,
            }
        payload: dict[str, Any] = {
            "format": "wecg_live_full_parallel_status_v1",
            "state": "starting" if self.full_running else "stopped",
            "runId": self._full_id,
            "completed": 0,
            "expected": 0,
            "readyWorkers": 0,
            "workerCount": self.config.full_processes,
            "poolReady": False,
            "startReleased": False,
            "processParallelism": self.config.full_processes,
            "threadsPerProcess": self.config.full_threads_per_process,
            "batchSize": 1,
            "nativeShotsPerRecord": 1,
            "turnaroundOnly": True,
        }
        try:
            observed = json.loads(
                (self._full_dir / "status.json").read_text(encoding="utf-8")
            )
            if isinstance(observed, dict) and observed.get("runId") == self._full_id:
                payload.update(observed)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        process = self._full_process
        return_code = process.poll() if process is not None else None
        payload["orchestratorRunning"] = return_code is None and process is not None
        payload["returnCode"] = return_code
        payload["directory"] = str(self._full_dir.relative_to(self.config.repo_root))
        if self._full_launch_log is not None:
            payload["launchLog"] = str(
                self._full_launch_log.relative_to(self.config.repo_root)
            )
        if (
            return_code is not None
            and payload.get("state")
            in {"prewarming", "ready", "starting", "running", "stopping"}
        ):
            payload["state"] = "error" if return_code else "complete"
            payload["message"] = payload.get("message") or (
                f"full-run orchestrator exited with code {return_code}"
            )
        return payload

    def _container_running(self, name: str | None = None) -> bool:
        container = name or self._worker_container
        if not container or shutil.which("docker") is None:
            return False
        completed = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", container],
            cwd=self.config.repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        return completed.returncode == 0 and completed.stdout.strip() == "true"

    def _worker_status(self) -> dict[str, Any]:
        if self._worker_dir is None or self._worker_id is None:
            return {
                "state": "stopped",
                "ready": False,
                "containerRunning": False,
                "modelResident": False,
            }
        payload: dict[str, Any] = {
            "workerId": self._worker_id,
            "state": "starting",
            "ready": False,
            "modelResident": False,
        }
        try:
            observed = json.loads(
                (self._worker_dir / "worker_status.json").read_text(encoding="utf-8")
            )
            if isinstance(observed, dict) and observed.get("workerId") == self._worker_id:
                payload.update(observed)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        running = self._container_running()
        payload["containerRunning"] = running
        payload["ready"] = bool(
            running
            and payload.get("modelResident")
            and payload.get("state") in {"ready", "running"}
        )
        if not running and payload.get("state") not in {"error", "stopped"}:
            payload["state"] = "stopped"
            payload["modelResident"] = False
        payload["directory"] = str(
            self._worker_dir.relative_to(self.config.repo_root)
        )
        payload["containerName"] = self._worker_container
        return payload

    def status(self) -> dict[str, Any]:
        checks = {
            "authorizationExported": bool(os.environ.get("LTSIM_AUTH_CODE")),
            "dockerAvailable": shutil.which("docker") is not None,
            "pythonAvailable": self.config.python_bin.is_file(),
            "checkpointAvailable": self.config.checkpoint.is_file(),
            "featuresAvailable": self.config.features.is_file(),
            "licenseManagerAvailable": (
                self.config.repo_root
                / "app/workspace/bitanswer/lt-simulator__LicenseManager64"
            ).is_file(),
            "fullRunnerAvailable": (
                self.config.repo_root
                / "tools/run_ecg_wecg_live_full_parallel.py"
            ).is_file(),
        }
        checkpoint_hash = None
        if checks["checkpointAvailable"]:
            checkpoint_hash = _sha256(self.config.checkpoint)
        checks["checkpointHashMatches"] = checkpoint_hash == EXPECTED_CHECKPOINT_SHA256
        available = all(checks.values())
        worker = self._worker_status()
        full = self.full_status()
        return {
            "configured": True,
            "available": available,
            "busy": self.busy or self.full_running,
            "checks": checks,
            "checkpointSha256": checkpoint_hash,
            "dockerImage": self.config.docker_image,
            "cpuThreads": self.config.cpu_threads,
            "sessionRoot": str(self.config.session_root),
            "preflightedTestNumbers": self._preflighted_test_numbers(),
            "worker": worker,
            "workerReady": bool(worker.get("ready")),
            "full": full,
            "fullRunning": self.full_running,
            "fullProcessParallelism": self.config.full_processes,
            "fullThreadsPerProcess": self.config.full_threads_per_process,
            "contract": "one selected patient, batch_size=1, one native shot",
        }

    def _stop_worker_unlocked(self) -> dict[str, Any]:
        container = self._worker_container
        was_running = self._container_running(container)
        if container and was_running:
            subprocess.run(
                ["docker", "stop", "--time", "2", container],
                cwd=self.config.repo_root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        self._worker_container = None
        self._worker_dir = None
        self._worker_id = None
        return {
            "format": "wecg_live_native_worker_control_v1",
            "stopped": was_running,
            "worker": self._worker_status(),
        }

    def stop_worker(self) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise LiveNativeBusy("another live native operation is already running")
        try:
            if self.full_running:
                raise LiveNativeBusy("the full native LTsim pool owns the runtime")
            return self._stop_worker_unlocked()
        finally:
            self._lock.release()

    def _remove_full_containers(self, status: dict[str, Any]) -> None:
        for worker in status.get("workers") or []:
            container = str(worker.get("containerName") or "").strip()
            if not container:
                continue
            subprocess.run(
                ["docker", "rm", "-f", container],
                cwd=self.config.repo_root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

    def stop_full(self) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise LiveNativeBusy("another live native operation is already running")
        try:
            before = self.full_status()
            process = self._full_process
            was_running = process is not None and process.poll() is None
            if was_running and process is not None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            after = self.full_status()
            self._remove_full_containers(after)
            return {
                "format": "wecg_live_full_parallel_control_v1",
                "stopped": was_running,
                "before": before,
                "full": after,
            }
        finally:
            self._lock.release()

    def _launch_full_unlocked(
        self, repository: RecordRepository, *, prewarm: bool
    ) -> dict[str, Any]:
        readiness = self.status()
        if not readiness["available"]:
            failed = [name for name, ok in readiness["checks"].items() if not ok]
            raise RuntimeError("full native preflight failed: " + ", ".join(failed))

        # The configured P x T pool owns the host runtime.  Stop the resident
        # single-record worker first so no hidden competitor survives.
        self._stop_worker_unlocked()
        run_id = (
            datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
            + f"_{uuid4().hex[:8]}"
        )
        full_root = self.config.session_root / "full_runs"
        full_root.mkdir(parents=True, exist_ok=True)
        run_dir = full_root / run_id
        launch_log = full_root / f"{run_id}.launch.log"
        manifest = full_root / f"{run_id}.manifest.txt"
        manifest.write_text(
            "\n".join(repository.record_ids()) + "\n", encoding="utf-8"
        )
        command = [
            str(self.config.python_bin),
            str(
                self.config.repo_root / "tools/run_ecg_wecg_live_full_parallel.py"
            ),
            "--repo-root",
            str(self.config.repo_root),
            "--checkpoint",
            str(self.config.checkpoint),
            "--features",
            str(self.config.features),
            "--manifest",
            str(manifest),
            "--run-dir",
            str(run_dir),
            "--docker-image",
            self.config.docker_image,
            "--processes",
            str(self.config.full_processes),
            "--threads-per-process",
            str(self.config.full_threads_per_process),
        ]
        if prewarm:
            command.append("--prewarm")
        with launch_log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(
                command,
                cwd=self.config.repo_root,
                env=os.environ.copy(),
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
            )
        self._full_process = process
        self._full_dir = run_dir
        self._full_id = run_id
        self._full_launch_log = launch_log
        accepted_states = {"prewarming", "ready"} if prewarm else {"starting", "running"}
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            full = self.full_status()
            if full.get("state") in accepted_states and (run_dir / "status.json").is_file():
                return {
                    "format": "wecg_live_full_parallel_control_v1",
                    "started": True,
                    "prewarm": prewarm,
                    "reused": False,
                    "full": full,
                    "worker": self._worker_status(),
                }
            if process.poll() is not None:
                raise RuntimeError(
                    f"full native runner exited with code {process.returncode}; "
                    f"see {launch_log}"
                )
            time.sleep(0.1)
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        self._remove_full_containers(self.full_status())
        raise TimeoutError("full native runner did not publish status in time")

    def prewarm_full(self, repository: RecordRepository) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise LiveNativeBusy("another live native operation is already running")
        try:
            if self.full_running:
                full = self.full_status()
                if full.get("state") in {"prewarming", "ready"}:
                    return {
                        "format": "wecg_live_full_parallel_control_v1",
                        "started": False,
                        "prewarm": True,
                        "reused": True,
                        "full": full,
                        "worker": self._worker_status(),
                    }
                raise LiveNativeBusy("the full native replay has already started")
            return self._launch_full_unlocked(repository, prewarm=True)
        finally:
            self._lock.release()

    def start_full(self, repository: RecordRepository) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise LiveNativeBusy("another live native operation is already running")
        try:
            if self.full_running:
                full = self.full_status()
                state = str(full.get("state") or "")
                if state == "prewarming":
                    raise LiveNativeBusy("the full LTsim pool is still prewarming")
                if state == "ready":
                    if self._full_dir is None:
                        raise RuntimeError("full LTsim pool has no active run directory")
                    start_signal = self._full_dir / "control/start.signal"
                    start_signal.parent.mkdir(parents=True, exist_ok=True)
                    start_signal.touch()
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        full = self.full_status()
                        if full.get("state") in {"starting", "running"}:
                            break
                        time.sleep(0.05)
                    return {
                        "format": "wecg_live_full_parallel_control_v1",
                        "started": True,
                        "released": True,
                        "reused": True,
                        "full": full,
                        "worker": self._worker_status(),
                    }
                return {
                    "format": "wecg_live_full_parallel_control_v1",
                    "started": False,
                    "reused": True,
                    "full": full,
                    "worker": self._worker_status(),
                }
            # Backwards-compatible direct start for API/CLI callers.  The
            # frontend normally calls prewarm_full first and releases READY.
            return self._launch_full_unlocked(repository, prewarm=False)
        finally:
            self._lock.release()

    def start_worker(
        self, repository: RecordRepository, *, wait_s: float | None = None
    ) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise LiveNativeBusy("another live native operation is already running")
        try:
            if self.full_running:
                raise LiveNativeBusy("the full native LTsim pool owns the runtime")
            readiness = self.status()
            if not readiness["available"]:
                failed = [name for name, ok in readiness["checks"].items() if not ok]
                raise RuntimeError(
                    "live native preflight failed: " + ", ".join(failed)
                )
            if readiness.get("workerReady"):
                return {
                    "format": "wecg_live_native_worker_control_v1",
                    "started": False,
                    "reused": True,
                    "worker": readiness["worker"],
                }

            profile_id = self._profile_id()
            container_name = f"cicc1000947-ecg-warm-{profile_id}"
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                cwd=self.config.repo_root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            worker_id = (
                datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
                + f"_{uuid4().hex[:8]}"
            )
            worker_dir = (
                self.config.session_root / "workers" / profile_id / worker_id
            )
            worker_dir.mkdir(parents=True, exist_ok=False)
            for queue_name in ("requests", "processing", "responses"):
                (worker_dir / queue_name).mkdir()
            manifest = worker_dir / "manifest.txt"
            manifest.write_text(
                "\n".join(repository.record_ids()) + "\n", encoding="utf-8"
            )
            worker_rel = worker_dir.relative_to(self.config.repo_root)
            checkpoint_rel = self.config.checkpoint.relative_to(self.config.repo_root)
            features_rel = self.config.features.relative_to(self.config.repo_root)
            manifest_rel = manifest.relative_to(self.config.repo_root)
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
                            "tools/ecg_wecg_live_native_worker.py",
                            "--checkpoint",
                            str(checkpoint_rel),
                            "--features",
                            str(features_rel),
                            "--manifest",
                            str(manifest_rel),
                            "--worker-dir",
                            str(worker_rel),
                            "--worker-id",
                            worker_id,
                            "--cpu-threads",
                            str(self.config.cpu_threads),
                            "--ltsim-noise-mse-scale",
                            "1.0",
                        ]
                    ),
                ]
            )
            command = [
                "docker",
                "run",
                "-d",
                "--rm",
                "--network",
                "none",
                "--name",
                container_name,
            ]
            if self.config.cpuset_cpus:
                command.extend(["--cpuset-cpus", self.config.cpuset_cpus])
            for variable in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                command.extend(["-e", f"{variable}={self.config.cpu_threads}"])
            command.extend(
                [
                    "-e",
                    "LTSIM_AUTH_CODE",
                    "-v",
                    f"{self.config.repo_root}:/workspace",
                    "-v",
                    f"{self.config.repo_root / 'app/workspace/bitanswer'}:/bitanswer",
                    self.config.docker_image,
                    "bash",
                    "-lc",
                    inner,
                ]
            )
            started = time.perf_counter()
            completed = subprocess.run(
                command,
                cwd=self.config.repo_root,
                env=os.environ.copy(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
                check=False,
            )
            (worker_dir / "worker_launch.log").write_text(
                f"returncode={completed.returncode}\n{_tail(completed.stdout or '')}",
                encoding="utf-8",
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"warm LTsim container failed to start; see {worker_dir / 'worker_launch.log'}"
                )
            self._worker_container = container_name
            self._worker_dir = worker_dir
            self._worker_id = worker_id
            deadline = time.monotonic() + float(
                wait_s if wait_s is not None else min(self.config.timeout_s, 180.0)
            )
            while time.monotonic() < deadline:
                worker = self._worker_status()
                if worker.get("ready"):
                    worker["startupWallS"] = time.perf_counter() - started
                    return {
                        "format": "wecg_live_native_worker_control_v1",
                        "started": True,
                        "reused": False,
                        "worker": worker,
                    }
                if worker.get("state") == "error":
                    raise RuntimeError(str(worker.get("message") or "warm worker failed"))
                if not worker.get("containerRunning"):
                    logs = subprocess.run(
                        ["docker", "logs", container_name],
                        cwd=self.config.repo_root,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                    (worker_dir / "worker_container.log").write_text(
                        _tail(logs.stdout or ""), encoding="utf-8"
                    )
                    raise RuntimeError(
                        f"warm LTsim worker exited during startup; see {worker_dir / 'worker_container.log'}"
                    )
                time.sleep(0.1)
            self._stop_worker_unlocked()
            raise TimeoutError("warm LTsim worker did not become ready in time")
        finally:
            self._lock.release()

    def _prepare_unlocked(
        self, index: int, repository: RecordRepository
    ) -> dict[str, Any]:
        record_ids = repository.record_ids()
        if not 0 <= index < len(record_ids):
            raise IndexError(
                f"live record index {index} is outside [0, {len(record_ids) - 1}]"
            )
        record_id = record_ids[index]
        preflight_dir = self._preflight_dir(index)
        preflight_dir.mkdir(parents=True, exist_ok=True)
        manifest = preflight_dir / "manifest.txt"
        expected_manifest = f"{record_id}\n"
        if manifest.exists() and manifest.read_text(encoding="utf-8") != expected_manifest:
            raise RuntimeError(f"live preflight identity mismatch: {manifest}")
        manifest.write_text(expected_manifest, encoding="utf-8")
        if not self._preflight_complete(preflight_dir):
            evaluation = self.config.repo_root / "tools/eval_ecg_wecg_sw2_native_gate.py"
            command = [
                str(self.config.python_bin),
                str(evaluation),
                "--backend",
                "fake",
                "--checkpoint",
                str(self.config.checkpoint),
                "--features",
                str(self.config.features),
                "--manifest",
                str(manifest),
                "--output",
                str(preflight_dir / "fake_gate.json"),
                "--threads",
                str(self.config.cpu_threads),
                "--summary-every",
                "1",
                "--stop-after",
                "1",
            ]
            self._run_command(
                command,
                log_path=preflight_dir / "fake_command.log",
                timeout_s=min(self.config.timeout_s, 120.0),
            )
            _write_json_atomic(
                preflight_dir / "preflight_contract.json",
                {
                    "format": "wecg_live_native_preflight_v1",
                    "recordId": record_id,
                    "checkpointSha256": EXPECTED_CHECKPOINT_SHA256,
                },
            )
        if not self._preflight_complete(preflight_dir):
            raise RuntimeError(f"live fake preflight did not pass: {preflight_dir}")
        return {
            "testNumber": index + 1,
            "recordId": record_id,
            "directory": str(preflight_dir.relative_to(self.config.repo_root)),
            "complete": True,
        }

    def prepare(self, index: int, repository: RecordRepository) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise LiveNativeBusy("another live native operation is already running")
        try:
            return self._prepare_unlocked(index, repository)
        finally:
            self._lock.release()

    def prepare_many(
        self, indices: list[int], repository: RecordRepository
    ) -> list[dict[str, Any]]:
        return [self.prepare(index, repository) for index in indices]

    def _run_command(
        self,
        command: list[str],
        *,
        log_path: Path,
        timeout_s: float,
        cleanup_container: str | None = None,
    ) -> None:
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=self.config.repo_root,
                env=os.environ.copy(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            output = (error.stdout or "") + (error.stderr or "")
            log_path.write_text(_tail(str(output)), encoding="utf-8")
            if cleanup_container:
                subprocess.run(
                    ["docker", "rm", "-f", cleanup_container],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            raise TimeoutError(
                f"live native command exceeded {timeout_s:.0f} seconds"
            ) from error
        elapsed = time.perf_counter() - started
        log_path.write_text(
            f"elapsed_s={elapsed:.6f}\nreturncode={completed.returncode}\n"
            f"{_tail(completed.stdout or '')}",
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"live native command failed (exit {completed.returncode}); "
                f"see {log_path}"
            )

    def infer(self, index: int, repository: RecordRepository) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise LiveNativeBusy("another live native inference is already running")
        try:
            if self.full_running:
                raise LiveNativeBusy("the full native LTsim pool owns the runtime")
            readiness = self.status()
            if not readiness["available"]:
                failed = [name for name, ok in readiness["checks"].items() if not ok]
                raise RuntimeError(
                    "live native preflight failed: " + ", ".join(failed)
                )
            if not readiness.get("workerReady"):
                raise RuntimeError(
                    "warm LTsim worker is not ready; press the start-LTsim button first"
                )

            record_ids = repository.record_ids()
            if not 0 <= index < len(record_ids):
                raise IndexError(
                    f"live record index {index} is outside [0, {len(record_ids) - 1}]"
                )
            record_id = record_ids[index]
            session_id = (
                datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
                + f"_test{index + 1:04d}_{uuid4().hex[:8]}"
            )
            session_dir = self.config.session_root / session_id
            session_dir.mkdir(parents=True, exist_ok=False)
            (session_dir / "selected_record.txt").write_text(
                f"test_number={index + 1}\nrecord_id={record_id}\n",
                encoding="utf-8",
            )
            if self._worker_dir is None or self._worker_id is None:
                raise RuntimeError("warm LTsim worker state is unavailable")
            job_id = f"{session_id}_{uuid4().hex[:6]}"
            request = {
                "format": "wecg_live_native_worker_request_v1",
                "workerId": self._worker_id,
                "jobId": job_id,
                "createdAt": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "index": index,
                "recordId": record_id,
                "batchSize": 1,
                "nativeShots": 1,
            }
            request_path = self._worker_dir / "requests" / f"{job_id}.json"
            response_path = self._worker_dir / "responses" / f"{job_id}.json"
            _write_json_atomic(request_path, request)
            wall_started = time.perf_counter()
            deadline = time.monotonic() + self.config.timeout_s
            while time.monotonic() < deadline and not response_path.is_file():
                if not self._container_running():
                    raise RuntimeError("warm LTsim worker stopped during inference")
                time.sleep(0.025)
            if not response_path.is_file():
                raise TimeoutError(
                    f"warm LTsim inference exceeded {self.config.timeout_s:.0f} seconds"
                )
            live_wall_s = time.perf_counter() - wall_started
            worker_result = json.loads(response_path.read_text(encoding="utf-8"))
            if worker_result.get("error"):
                raise RuntimeError(
                    f"warm worker {worker_result['error']}: {worker_result.get('message', '')}"
                )
            if (
                worker_result.get("workerId") != self._worker_id
                or worker_result.get("jobId") != job_id
                or worker_result.get("recordId") != record_id
            ):
                raise RuntimeError("live native output identity check failed")

            contract = {
                "format": "wecg_live_native_session_contract_v1",
                "teamRegistrationId": "CICC1000947",
                "checkpoint": str(
                    self.config.checkpoint.relative_to(self.config.repo_root)
                ),
                "checkpointSha256": EXPECTED_CHECKPOINT_SHA256,
                "testNumber": index + 1,
                "recordId": record_id,
                "execution": {
                    "backend": "ltsim",
                    "batchSize": 1,
                    "nativeShots": 1,
                    "warmPersistentWorker": True,
                    "workerId": self._worker_id,
                    "noiseMseScale": 1.0,
                },
                "completeStrictReferenceAvailable": True,
            }
            private_row = {
                "format": "ecg_wecg_live_native_record_v1",
                "backend": "ltsim",
                "sample_index": index,
                "record_id": record_id,
                "target": int(worker_result["target"]),
                "strict_prediction": int(worker_result["strictPrediction"]),
                "strict_score": float(worker_result["strictScore"]),
                "strict_margin": float(worker_result["strictMargin"]),
                "strict_correct": bool(worker_result["strictCorrect"]),
                "observed_prediction": int(worker_result["observedPrediction"]),
                "observed_score": float(worker_result["observedScore"]),
                "observed_margin": float(worker_result["observedMargin"]),
                "observed_correct": bool(worker_result["observedCorrect"]),
                "prediction_agreement": bool(worker_result["predictionAgreement"]),
                "elapsed_s": float(worker_result["elapsedS"]),
                "worker_id": self._worker_id,
                "job_id": job_id,
            }
            summary = {
                "format": "wecg_live_native_session_summary_v1",
                "complete": True,
                "completed": 1,
                "expected": 1,
                "backend": "ltsim",
                "batchSize": 1,
                "nativeShots": 1,
                "nativeElapsedS": float(worker_result["elapsedS"]),
                "requestWallS": live_wall_s,
                "worker": self._worker_status(),
            }
            contract_path = session_dir / "contract.json"
            progress_path = session_dir / "ltsim_progress.jsonl"
            _write_json_atomic(contract_path, contract)
            progress_path.write_text(
                json.dumps(private_row, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            _write_json_atomic(session_dir / "ltsim_summary.json", summary)
            (session_dir / "native_command.log").write_text(
                f"worker_id={self._worker_id}\njob_id={job_id}\n"
                f"request_wall_s={live_wall_s:.6f}\n"
                f"native_elapsed_s={float(worker_result['elapsedS']):.6f}\n",
                encoding="utf-8",
            )
            provenance = {
                "format": "wecg_live_native_provenance_v1",
                "generatedAt": datetime.now().astimezone().isoformat(
                    timespec="milliseconds"
                ),
                "sessionId": session_id,
                "requestNonce": job_id,
                "workerId": self._worker_id,
                "recordId": record_id,
                "testNumber": index + 1,
                "checkpointSha256": EXPECTED_CHECKPOINT_SHA256,
                "contractSha256": _sha256(contract_path),
                "nativeResultSha256": _sha256(progress_path),
                "batchSize": 1,
                "nativeShots": 1,
                "freshWorkerExecution": True,
            }
            fingerprint = hashlib.sha256(
                json.dumps(
                    provenance, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest()
            provenance["fingerprintSha256"] = fingerprint
            _write_json_atomic(session_dir / "provenance.json", provenance)

            preview = repository.record(index, audit=False, include_signal=True)
            record = {
                **preview,
                "sampleIndex": index,
                "recordId": record_id,
                "processed": True,
                "backend": "ltsim",
                "batchSize": 1,
                "nativeShots": 1,
                "observedPrediction": int(worker_result["observedPrediction"]),
                "observedScore": float(worker_result["observedScore"]),
                "observedMargin": float(worker_result["observedMargin"]),
                "strictPrediction": int(worker_result["strictPrediction"]),
                "strictScore": float(worker_result["strictScore"]),
                "strictMargin": float(worker_result["strictMargin"]),
                "predictionAgreement": bool(worker_result["predictionAgreement"]),
                "elapsedS": float(worker_result["elapsedS"]),
                "liveWallS": live_wall_s,
                "liveSessionId": session_id,
                "warmWorker": True,
                "liveFingerprint": fingerprint[:16],
            }
            # The public live response intentionally excludes the ground-truth
            # target and correctness fields, even though the evaluator stores
            # them in the private session evidence.
            for hidden in ("target", "observedCorrect", "strictCorrect"):
                record.pop(hidden, None)
            response = {
                "format": "wecg_live_native_result_v1",
                "record": record,
                "session": {
                    "id": session_id,
                    "directory": str(session_dir.relative_to(self.config.repo_root)),
                    "batchSize": 1,
                    "nativeShots": 1,
                    "freshNative": True,
                    "warmWorker": True,
                    "workerId": self._worker_id,
                    "generatedAt": provenance["generatedAt"],
                    "requestNonce": job_id,
                    "resultFingerprint": fingerprint,
                    "reference": "complete frozen-test strict/native evidence is separate from this fresh run",
                },
            }
            _write_json_atomic(session_dir / "public_response.json", response)
            return response
        finally:
            self._lock.release()
