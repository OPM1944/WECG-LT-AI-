"""Progress snapshots for long, append-only official-test evaluations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any


def progress_snapshot(path: Path) -> dict[str, Any]:
    completed = 0
    correct = 0
    elapsed_s = 0.0
    last_index: int | None = None
    last_elapsed_s: float | None = None
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                index = row.get("sample_index")
                if not isinstance(index, int):
                    continue
                completed += 1
                correct += int(bool(row.get("correct")))
                value = float(row.get("elapsed_s", 0.0))
                elapsed_s += value
                last_index = index
                last_elapsed_s = value
    return {
        "completed": completed,
        "correct": correct,
        "accuracy": correct / completed if completed else None,
        "inference_elapsed_s": elapsed_s,
        "mean_s_per_object": elapsed_s / completed if completed else None,
        "last_index": last_index,
        "last_elapsed_s": last_elapsed_s,
        "progress_mtime_s": path.stat().st_mtime if path.exists() else None,
    }


def available_memory_bytes() -> int | None:
    path = Path("/proc/meminfo")
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def make_heartbeat(
    snapshot: dict[str, Any],
    *,
    expected: int,
    previous_completed: int,
    interval_s: float,
    now_s: float,
    started_s: float,
    stale_after_s: float,
) -> dict[str, Any]:
    completed = int(snapshot["completed"])
    recent_rate = max(completed - previous_completed, 0) / max(interval_s, 1e-9)
    remaining = max(expected - completed, 0)
    eta_s = remaining / recent_rate if recent_rate > 0 else None
    mtime = snapshot.get("progress_mtime_s")
    stale_s = now_s - float(mtime) if mtime is not None else now_s - started_s
    complete = completed == expected
    status = "complete" if complete else ("stalled" if stale_s >= stale_after_s else "running")
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    return {
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "status": status,
        "completed": completed,
        "expected": expected,
        "progress_fraction": completed / expected,
        "correct": int(snapshot["correct"]),
        "running_accuracy": snapshot["accuracy"],
        "inference_elapsed_s": float(snapshot["inference_elapsed_s"]),
        "mean_s_per_object": snapshot["mean_s_per_object"],
        "last_index": snapshot["last_index"],
        "last_elapsed_s": snapshot["last_elapsed_s"],
        "recent_objects_per_minute": recent_rate * 60.0,
        "eta_s": eta_s,
        "stale_s": stale_s,
        "host_load_1m": float(load[0]),
        "host_load_5m": float(load[1]),
        "host_load_15m": float(load[2]),
        "host_cpu_count": os.cpu_count(),
        "host_available_memory_bytes": available_memory_bytes(),
        "monitor_elapsed_s": now_s - started_s,
    }


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "--:--:--"
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

