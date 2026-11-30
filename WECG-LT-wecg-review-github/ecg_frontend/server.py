#!/usr/bin/env python3
"""Local server for the WECG-LT ECG现场演示.

The service merges the four frozen TailRisk epoch-7 test shards back into the
single 1,537-record Chapman manifest order.  The default mode is read-only.
With ``--enable-live-native`` it may additionally run one selected record in a
separate session directory; frozen benchmark files are never modified.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
from threading import RLock
import time
from typing import Any, Iterable, Mapping
from urllib.parse import parse_qs, urlparse

try:
    from ecg_frontend.live_native import (
        LiveNativeBusy,
        LiveNativeConfig,
        LiveNativeRunner,
    )
except ModuleNotFoundError:  # direct ``python ecg_frontend/server.py`` execution
    from live_native import LiveNativeBusy, LiveNativeConfig, LiveNativeRunner


FRONTEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = FRONTEND_DIR.parent
DEFAULT_RUN_DIR = (
    REPO_ROOT
    / "outputs/rhythmtail_lt/blade_rank_20260719/"
    "gazelle_twin_tailrisk/late2_r1_frozen_test_native_4x8"
)
DEFAULT_MANIFEST = REPO_ROOT / "outputs/rhythmtail_lt/splits/chapman_test.txt"
DEFAULT_CACHE_DIR = REPO_ROOT / "data/ecg_csn/cache_chapman_250hz"
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "outputs/rhythmtail_lt/wecg_twin_tailrisk_20260720/l3/best.pt"
)
DEFAULT_FEATURES = (
    REPO_ROOT
    / "outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720/qrs_organized_features.npz"
)
DEFAULT_LIVE_SESSION_ROOT = REPO_ROOT / "outputs/rhythmtail_lt/live_native_demo"
# The launcher normally passes ``--live-python-bin`` explicitly.  Keeping the
# module default tied to the current interpreter makes direct invocation
# portable across machines and avoids a user-specific absolute path.
PREFERRED_HOST_PYTHON = Path(os.environ.get("PYTHON_BIN", os.sys.executable))
EXPECTED_SHARDS = 4
EXPECTED_RECORDS = 1537
EXPECTED_CHECKPOINT_SHA256 = (
    "890c0dedde017dfc10bb0efc315d246ebcd6aaf1b7414df6e393f071ee7796bb"
)
API_FORMAT = "wecg_frontend_api_v1"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _iso_timestamp(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")


def _finite_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _metrics(rows: Iterable[Mapping[str, Any]], prediction_key: str) -> dict[str, Any]:
    tp = tn = fp = fn = 0
    for row in rows:
        target = int(row["target"])
        prediction = int(row[prediction_key])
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
    if not samples:
        return {"samples": 0, "correct": 0}
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    positive_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    negative_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    return {
        "samples": samples,
        "correct": tp + tn,
        "accuracy": (tp + tn) / samples,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "macro_f1": (positive_f1 + negative_f1) / 2,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


class LegacyTailRiskRepository:
    """Validated read view over one merged TailRisk frozen-test result stream."""

    def __init__(
        self,
        *,
        run_dir: Path = DEFAULT_RUN_DIR,
        manifest: Path = DEFAULT_MANIFEST,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        stale_after_s: float = 8.0,
        preview_samples: int = 500,
    ) -> None:
        if stale_after_s <= 0:
            raise ValueError("stale_after_s must be positive")
        if preview_samples < 2:
            raise ValueError("preview_samples must be at least two")
        self.run_dir = run_dir.resolve()
        self.manifest_path = manifest.resolve()
        self.cache_dir = cache_dir.resolve()
        self.stale_after_s = float(stale_after_s)
        self.preview_samples = int(preview_samples)
        self._lock = RLock()
        self._manifest_key: tuple[int, int] | None = None
        self._record_ids: tuple[str, ...] = ()
        self._progress_key: tuple[tuple[int, int] | None, ...] | None = None
        self._rows: dict[int, dict[str, Any]] = {}
        self._metadata_key: tuple[int, int] | None = None
        self._metadata: dict[str, Any] | None = None
        self._cache_index: dict[str, int] = {}
        self._signals: Any = None
        self._numpy_error: str | None = None

    @property
    def paired_report_path(self) -> Path:
        return self.run_dir / "paired_report.json"

    def shard_dir(self, shard: int) -> Path:
        return self.run_dir / f"shard_{shard}"

    def shard_manifest_path(self, shard: int) -> Path:
        return self.run_dir / "manifests" / f"test_shard_{shard}.txt"

    @staticmethod
    def _stat_key(path: Path) -> tuple[int, int]:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size

    @staticmethod
    def _optional_stat_key(path: Path) -> tuple[int, int] | None:
        try:
            return OfficialTestRepository._stat_key(path)
        except FileNotFoundError:
            return None

    @staticmethod
    def _read_ids(path: Path) -> tuple[str, ...]:
        values = tuple(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if not values or len(values) != len(set(values)):
            raise ValueError(f"manifest is empty or contains duplicate IDs: {path}")
        return values

    def record_ids(self) -> tuple[str, ...]:
        key = self._stat_key(self.manifest_path)
        with self._lock:
            if key == self._manifest_key:
                return self._record_ids
            values = self._read_ids(self.manifest_path)
            if len(values) != EXPECTED_RECORDS:
                raise ValueError(f"Chapman test manifest must contain {EXPECTED_RECORDS} IDs")
            self._record_ids = values
            self._manifest_key = key
            return values

    def _shard_ids(self, shard: int) -> tuple[str, ...]:
        values = self._read_ids(self.shard_manifest_path(shard))
        if values != self.record_ids()[shard::EXPECTED_SHARDS]:
            raise ValueError(f"shard {shard} is not the expected round-robin manifest slice")
        return values

    def progress_rows(self) -> dict[int, dict[str, Any]]:
        paths = [self.shard_dir(shard) / "ltsim_progress.jsonl" for shard in range(EXPECTED_SHARDS)]
        key = tuple(self._optional_stat_key(path) for path in paths)
        with self._lock:
            if key == self._progress_key:
                return dict(self._rows)
            global_ids = self.record_ids()
            global_index = {record_id: index for index, record_id in enumerate(global_ids)}
            rows: dict[int, dict[str, Any]] = {}
            for shard, path in enumerate(paths):
                shard_ids = self._shard_ids(shard)
                try:
                    text = path.read_text(encoding="utf-8")
                except FileNotFoundError:
                    continue
                lines = text.splitlines()
                for position, line in enumerate(lines):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        if position == len(lines) - 1 and not text.endswith("\n"):
                            break
                        raise ValueError(f"invalid native progress JSONL line {position + 1}: {path}")
                    if row.get("format") != "ecg_rhythm_official_test_record_v1":
                        raise ValueError("unsupported native progress row format")
                    local_index = int(row["sample_index"])
                    if not 0 <= local_index < len(shard_ids):
                        raise ValueError(f"shard {shard} native sample index is out of range")
                    record_id = str(row["record_id"])
                    if record_id != shard_ids[local_index]:
                        raise ValueError(f"shard {shard} progress identity differs from manifest")
                    index = global_index[record_id]
                    if index in rows:
                        raise ValueError(f"duplicate merged native record: {record_id}")
                    rows[index] = {**row, "_global_sample_index": index, "_shard": shard}
            self._rows = rows
            self._progress_key = key
            return dict(rows)

    def _load_cache(self) -> None:
        metadata_path = self.cache_dir / "metadata.json"
        key = self._stat_key(metadata_path)
        with self._lock:
            if key == self._metadata_key and (self._signals is not None or self._numpy_error):
                return
            metadata = _read_json(metadata_path)
            if metadata is None or metadata.get("format") != "csn_single_lead_cache_v1":
                raise ValueError("unsupported or missing Chapman lead cache metadata")
            if "II" not in metadata.get("leads", ()):
                raise ValueError("Chapman cache does not contain Lead II")
            record_ids = tuple(str(value) for value in metadata["record_ids"])
            if len(record_ids) != len(set(record_ids)):
                raise ValueError("Chapman cache metadata contains duplicate record IDs")
            self._metadata = metadata
            self._cache_index = {record_id: index for index, record_id in enumerate(record_ids)}
            self._metadata_key = key
            self._signals = None
            self._numpy_error = None
            try:
                import numpy as np

                signals = np.load(
                    self.cache_dir / str(metadata["files"]["II"]),
                    mmap_mode="r",
                    allow_pickle=False,
                )
                expected_shape = (len(record_ids), int(metadata["target_samples"]))
                if tuple(signals.shape) != expected_shape:
                    raise ValueError(
                        f"Chapman Lead-II cache shape {tuple(signals.shape)} != {expected_shape}"
                    )
                self._signals = signals
            except ImportError as error:
                self._numpy_error = f"NumPy unavailable: {error}"

    def _waveform(self, record_id: str) -> dict[str, Any]:
        self._load_cache()
        if self._signals is None:
            return {
                "signal": None,
                "waveformAvailable": False,
                "waveformReason": self._numpy_error or "Lead-II cache unavailable",
            }
        index = self._cache_index.get(record_id)
        if index is None:
            raise KeyError(f"record {record_id!r} is absent from the Chapman cache")
        import numpy as np

        raw = np.asarray(self._signals[index], dtype=np.float32)
        boundaries = np.linspace(0, raw.size, self.preview_samples + 1, dtype=np.int64)
        preview = [
            round(float(np.mean(raw[boundaries[i] : boundaries[i + 1]])), 5)
            for i in range(self.preview_samples)
        ]
        return {
            "signal": preview,
            "waveformAvailable": True,
            "sampleRateHz": int(self._metadata["target_sample_rate"]),
            "inputSamples": int(self._metadata["target_samples"]),
            "durationSeconds": int(self._metadata["target_samples"])
            / int(self._metadata["target_sample_rate"]),
            "previewSamples": self.preview_samples,
            "minMv": round(float(raw.min()), 5),
            "maxMv": round(float(raw.max()), 5),
            "rmsMv": round(float(np.sqrt(np.mean(np.square(raw)))), 5),
            "peakToPeakMv": round(float(np.ptp(raw)), 5),
        }

    @staticmethod
    def _public_row(row: Mapping[str, Any], *, audit: bool) -> dict[str, Any]:
        result: dict[str, Any] = {
            "processed": True,
            "backend": row.get("backend"),
            "batchSize": 1,
            "nativeShots": 1,
            "observedPrediction": int(row["observed_prediction"]),
            "observedScore": float(row["observed_score"]),
            "observedMargin": float(row["observed_margin"]),
            "strictPrediction": int(row["strict_prediction"]),
            "strictScore": float(row["strict_score"]),
            "strictMargin": float(row["strict_margin"]),
            "predictionAgreement": bool(row["prediction_agreement"]),
            # Retained for audit/API use, but the UI never presents this sharded
            # simulator wall value as a single-sample scoring latency.
            "elapsedS": float(row["elapsed_s"]),
        }
        if audit:
            result.update(
                {
                    "target": int(row["target"]),
                    "observedCorrect": bool(row["observed_correct"]),
                    "strictCorrect": bool(row["strict_correct"]),
                }
            )
        return result

    def record(self, index: int, *, audit: bool, include_signal: bool = True) -> dict[str, Any]:
        record_ids = self.record_ids()
        if not 0 <= index < len(record_ids):
            raise IndexError(f"record index {index} is outside [0, {len(record_ids) - 1}]")
        record_id = record_ids[index]
        row = self.progress_rows().get(index)
        result: dict[str, Any] = {
            "sampleIndex": index,
            "recordId": record_id,
            "processed": row is not None,
            "batchSize": 1,
            "nativeShots": 1,
        }
        if row is not None:
            result.update(self._public_row(row, audit=audit))
        if include_signal:
            result.update(self._waveform(record_id))
        return result

    def records(self, offset: int, limit: int, *, audit: bool) -> dict[str, Any]:
        record_ids = self.record_ids()
        offset = max(0, min(offset, len(record_ids)))
        stop = min(len(record_ids), offset + limit)
        rows = self.progress_rows()
        items: list[dict[str, Any]] = []
        for index in range(offset, stop):
            row = rows.get(index)
            item: dict[str, Any] = {
                "sampleIndex": index,
                "recordId": record_ids[index],
                "processed": row is not None,
                "batchSize": 1,
                "nativeShots": 1,
            }
            if row is not None:
                item.update(self._public_row(row, audit=audit))
            items.append(item)
        return {
            "format": API_FORMAT,
            "offset": offset,
            "limit": limit,
            "total": len(record_ids),
            "completed": len(rows),
            "records": items,
        }

    def _source_views(self) -> list[dict[str, Any]]:
        views: list[dict[str, Any]] = []
        common_checkpoint: str | None = None
        common_resources: dict[str, Any] | None = None
        for shard in range(EXPECTED_SHARDS):
            shard_dir = self.shard_dir(shard)
            contract = _read_json(shard_dir / "contract.json") or {}
            summary = _read_json(shard_dir / "ltsim_summary.json")
            heartbeat = _read_json(shard_dir / "ltsim_heartbeat_latest.json")
            fake_summary = _read_json(shard_dir / "fake_summary.json")
            shard_ids = self._shard_ids(shard)
            candidate = contract.get("candidate") or {}
            execution = contract.get("execution") or {}
            resources = contract.get("resources") or {}
            checkpoint = candidate.get("checkpoint_sha256")
            if checkpoint != EXPECTED_CHECKPOINT_SHA256:
                raise ValueError(f"shard {shard} is not the frozen TailRisk epoch-7 checkpoint")
            if execution.get("batch_size") != 1 or execution.get("one_native_shot_per_patient") is not True:
                raise ValueError(f"shard {shard} deployment contract is not bs=1 one-shot")
            if not contract.get("selection_frozen_before_test_replay"):
                raise ValueError(f"shard {shard} selection was not frozen before test")
            if int((contract.get("data") or {}).get("records", -1)) != len(shard_ids):
                raise ValueError(f"shard {shard} contract record count differs from manifest")
            if common_checkpoint is None:
                common_checkpoint = checkpoint
                common_resources = resources
            elif checkpoint != common_checkpoint or resources != common_resources:
                raise ValueError("frozen shards do not share one checkpoint/resource contract")
            heartbeat_path = shard_dir / "ltsim_heartbeat_latest.json"
            views.append(
                {
                    "shard": shard,
                    "records": len(shard_ids),
                    "contract": contract,
                    "summary": summary,
                    "heartbeat": heartbeat,
                    "fakeSummary": fake_summary,
                    "heartbeatMtime": (
                        heartbeat_path.stat().st_mtime if heartbeat_path.exists() else None
                    ),
                }
            )
        return views

    def status(self) -> dict[str, Any]:
        now = time.time()
        record_ids = self.record_ids()
        rows = self.progress_rows()
        views = self._source_views()
        paired = _read_json(self.paired_report_path)
        completed = len(rows)
        summaries_complete = all(
            view["summary"]
            and view["summary"].get("complete")
            and int(view["summary"].get("completed", -1)) == view["records"]
            for view in views
        )
        metrics_are_final = bool(
            paired
            and int(paired.get("samples", -1)) == len(record_ids)
            and completed == len(record_ids)
            and summaries_complete
        )
        heartbeat_mtimes = [view["heartbeatMtime"] for view in views if view["heartbeatMtime"]]
        latest_mtime = max(heartbeat_mtimes, default=None)
        heartbeat_age = now - latest_mtime if latest_mtime is not None else None
        any_running = any(
            view["heartbeat"] and view["heartbeat"].get("state") == "running"
            for view in views
        )
        if metrics_are_final:
            state = "complete"
        elif completed >= len(record_ids):
            state = "finalizing"
        elif not rows and not any(view["heartbeat"] for view in views):
            state = "unavailable"
        elif any_running and heartbeat_age is not None and heartbeat_age <= self.stale_after_s:
            state = "running"
        else:
            state = "paused"

        eta_values = [
            _finite_float((view["heartbeat"] or {}).get("estimated_remaining_s"))
            for view in views
        ]
        eta_s = max((value for value in eta_values if value is not None), default=None)
        if state == "complete":
            eta_s = 0.0

        latest_index = max(rows) if rows else None
        latest = None
        if latest_index is not None:
            latest_row = rows[latest_index]
            latest = {
                "sampleIndex": latest_index,
                "recordId": record_ids[latest_index],
                **self._public_row(latest_row, audit=False),
            }

        if paired:
            candidate_native = paired["candidate"]["native"]
            candidate_strict = paired["candidate"]["strict"]
            baseline_native = paired["baseline"]["native"]
        else:
            ordered_rows = [rows[index] for index in sorted(rows)]
            candidate_native = _metrics(ordered_rows, "observed_prediction")
            candidate_strict = _metrics(ordered_rows, "strict_prediction")
            baseline_native = None
        agreement = (
            sum(bool(row["prediction_agreement"]) for row in rows.values()) / completed
            if completed
            else None
        )
        summary_view = {
            "complete": metrics_are_final,
            "completed": completed,
            "expected": len(record_ids),
            "claimBoundary": "merged frozen TailRisk epoch-7 native LTsim result stream",
            "observed": candidate_native,
            "strict": candidate_strict,
            "compiledVsStrict": {"prediction_agreement": agreement},
            "baselineNative": baseline_native,
            "candidateVsBaseline": (
                {
                    "nativeDeltaCorrect": int(candidate_native["correct"])
                    - int(baseline_native["correct"]),
                    "nativeDeltaAccuracyPp": (
                        float(candidate_native["accuracy"])
                        - float(baseline_native["accuracy"])
                    )
                    * 100,
                    "paired": paired.get("paired_native"),
                }
                if paired and baseline_native
                else None
            ),
            "strictToNative": paired.get("candidate_strict_to_native") if paired else None,
            "nativeMinusStrictCorrect": (
                paired.get("candidate_native_minus_strict_correct") if paired else None
            ),
            "gazelleLatencyS": float(views[0]["contract"]["resources"]["gazelle_latency_s"]),
            # Deliberately no aggregate wall-time field: the four-shard wall
            # measurement is not a bs=1 single-sample scoring latency.
        }
        fake_complete = all(
            view["fakeSummary"]
            and view["fakeSummary"].get("complete")
            and (view["fakeSummary"].get("fake_parity_gates") or {}).get("all")
            for view in views
        )
        contract = views[0]["contract"]
        resources = contract["resources"]
        file_views = {
            "heartbeat": {
                "path": f"{_relative(self.run_dir)}/merged-heartbeat-snapshots",
                "available": all(view["heartbeat"] is not None for view in views),
                "updatedAt": _iso_timestamp(latest_mtime),
            },
            "summary": {
                "path": _relative(self.paired_report_path),
                "available": paired is not None,
            },
            "progress": {
                "path": f"{_relative(self.run_dir)}/merged-native-result-stream",
                "available": bool(rows),
                "records": completed,
            },
            "contract": {
                "path": contract["candidate"]["checkpoint"],
                "available": True,
            },
        }
        return {
            "format": API_FORMAT,
            "source": "TailRisk epoch 7 frozen Chapman test · merged native stream",
            "transport": "read-only API + real Lead II cache",
            "state": state,
            "completed": completed,
            "expected": len(record_ids),
            "progress": completed / len(record_ids),
            "etaSeconds": eta_s,
            "heartbeatAgeS": heartbeat_age,
            "updatedAt": _iso_timestamp(latest_mtime),
            "metricsAreFinal": metrics_are_final,
            "metricsAsOf": completed,
            "freshAvailable": state == "running",
            "waveformPreviewAvailable": self._numpy_error is None,
            "lastRecord": latest,
            "processedIndices": sorted(rows),
            "heartbeat": {
                "state": state,
                "completed": completed,
                "expected": len(record_ids),
                "oneNativeShotPerPatient": True,
            },
            "summary": summary_view,
            "fakeSummary": {
                "complete": fake_complete,
                "completed": completed if fake_complete else 0,
                "expected": len(record_ids),
                "strict": candidate_strict,
                "parityGates": {"all": fake_complete},
                "claimBoundary": "compiled-fake parity reference; not a native measurement",
            },
            "contract": {
                "selectionFrozenBeforeTestReplay": True,
                "modelName": paired["candidate"]["name"] if paired else "fullchain_twin_tailrisk_e7",
                "tailRiskEpoch": 7,
                "candidate": contract["candidate"],
                "data": {"records": len(record_ids), "manifest": _relative(self.manifest_path)},
                "execution": {
                    **contract["execution"],
                    "batch_size": 1,
                    "one_native_shot_per_patient": True,
                },
                "resources": resources,
                "training": {
                    "trainingTwinPathsPerPatient": 4,
                    "deploymentNativeShotsPerPatient": 1,
                    "tailRiskObjective": "optimize the bad tail during training",
                },
            },
            "files": file_views,
        }


class OfficialTestRepository:
    """Validated read-only view of the complete WECG-L3 native test evidence.

    The recorded demonstration and the on-site service intentionally consume the
    same compact evidence file.  This prevents the UI from silently falling back
    to the earlier RhythmTail/TailRisk checkpoint.
    """

    EVIDENCE_FORMAT = "wecg_l3_dynamic_video_evidence_v1"

    def __init__(
        self,
        *,
        evidence_path: Path = FRONTEND_DIR / "assets/wecg-l3-native-test.json",
        run_dir: Path | None = None,
        manifest: Path = DEFAULT_MANIFEST,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        stale_after_s: float = 8.0,
        preview_samples: int = 500,
    ) -> None:
        del run_dir, cache_dir, stale_after_s
        if preview_samples < 2:
            raise ValueError("preview_samples must be at least two")
        self.evidence_path = evidence_path.resolve()
        self.manifest_path = manifest.resolve()
        self.preview_samples = int(preview_samples)
        self._payload = self._load_payload()
        self._records = tuple(self._payload["records"])
        self._record_ids = tuple(str(row["recordId"]) for row in self._records)
        manifest_ids = LegacyTailRiskRepository._read_ids(self.manifest_path)
        if manifest_ids != self._record_ids:
            raise ValueError("WECG evidence order differs from the frozen Chapman test manifest")

    def _load_payload(self) -> dict[str, Any]:
        payload = _read_json(self.evidence_path)
        if payload is None or payload.get("format") != self.EVIDENCE_FORMAT:
            raise ValueError("unsupported or missing WECG-L3 frontend evidence")
        records = payload.get("records")
        if not isinstance(records, list) or len(records) != EXPECTED_RECORDS:
            raise ValueError(f"WECG evidence must contain {EXPECTED_RECORDS} records")
        indices = [int(row.get("sampleIndex", -1)) for row in records]
        if indices != list(range(EXPECTED_RECORDS)):
            raise ValueError("WECG evidence sample indices are not contiguous")
        if len({str(row.get("recordId")) for row in records}) != EXPECTED_RECORDS:
            raise ValueError("WECG evidence contains duplicate record IDs")
        model = payload.get("model") or {}
        if model.get("name") != "WECG-L3" or int(model.get("params", -1)) != 11769:
            raise ValueError("frontend evidence is not the frozen WECG-L3 model")
        summary = payload.get("summary") or {}
        if int((summary.get("native") or {}).get("samples", -1)) != EXPECTED_RECORDS:
            raise ValueError("WECG native summary is incomplete")
        return payload

    def record_ids(self) -> tuple[str, ...]:
        return self._record_ids

    @staticmethod
    def _metric_view(source: Mapping[str, Any]) -> dict[str, Any]:
        tp = int(source["tp"])
        tn = int(source["tn"])
        fp = int(source["fp"])
        fn = int(source["fn"])
        samples = tp + tn + fp + fn
        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        positive_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        negative_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
        return {
            "samples": samples,
            "correct": tp + tn,
            "accuracy": (tp + tn) / max(samples, 1),
            "balanced_accuracy": (sensitivity + specificity) / 2,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "macro_f1": (positive_f1 + negative_f1) / 2,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }

    @staticmethod
    def _logit(score: float) -> float:
        clipped = min(max(float(score), 1e-8), 1.0 - 1e-8)
        return math.log(clipped / (1.0 - clipped))

    @classmethod
    def _public_row(cls, row: Mapping[str, Any], *, audit: bool) -> dict[str, Any]:
        observed_score = float(row["observedScore"])
        strict_score = float(row["strictScore"])
        result: dict[str, Any] = {
            "processed": True,
            "backend": "ltsim",
            "batchSize": 1,
            "nativeShots": 1,
            "observedPrediction": int(row["observedPrediction"]),
            "observedScore": observed_score,
            "observedMargin": cls._logit(observed_score),
            "strictPrediction": int(row["strictPrediction"]),
            "strictScore": strict_score,
            "strictMargin": cls._logit(strict_score),
            "predictionAgreement": int(row["observedPrediction"])
            == int(row["strictPrediction"]),
        }
        if audit:
            result.update(
                {
                    "target": int(row["target"]),
                    "observedCorrect": bool(row["observedCorrect"]),
                    "strictCorrect": bool(row["strictCorrect"]),
                }
            )
        return result

    def _waveform(self, row: Mapping[str, Any]) -> dict[str, Any]:
        import array
        import base64
        import sys

        encoded = row.get("signalQ16B64")
        if not isinstance(encoded, str):
            return {"signal": None, "waveformAvailable": False}
        values = array.array("h")
        values.frombytes(base64.b64decode(encoded, validate=True))
        if sys.byteorder != "little":
            values.byteswap()
        scale = float(self._payload["meta"].get("signalScaleMv", 0.0005))
        signal = [round(int(value) * scale, 5) for value in values]
        if len(signal) != self.preview_samples:
            raise ValueError("WECG waveform preview length differs from the frontend contract")
        rms = math.sqrt(sum(value * value for value in signal) / max(len(signal), 1))
        meta = self._payload["meta"]
        return {
            "signal": signal,
            "waveformAvailable": True,
            "sampleRateHz": int(meta["sampleRateHz"]),
            "inputSamples": int(meta["inputSamples"]),
            "durationSeconds": float(meta["durationSeconds"]),
            "previewSamples": len(signal),
            "minMv": min(signal),
            "maxMv": max(signal),
            "rmsMv": round(rms, 5),
            "peakToPeakMv": round(max(signal) - min(signal), 5),
        }

    def progress_rows(self) -> dict[int, dict[str, Any]]:
        return {index: dict(row) for index, row in enumerate(self._records)}

    def record(self, index: int, *, audit: bool, include_signal: bool = True) -> dict[str, Any]:
        if not 0 <= index < len(self._records):
            raise IndexError(f"record index {index} is outside [0, {len(self._records) - 1}]")
        row = self._records[index]
        result = {
            "sampleIndex": index,
            "recordId": str(row["recordId"]),
            **self._public_row(row, audit=audit),
        }
        if include_signal:
            result.update(self._waveform(row))
        return result

    def records(self, offset: int, limit: int, *, audit: bool) -> dict[str, Any]:
        offset = max(0, min(int(offset), len(self._records)))
        stop = min(len(self._records), offset + int(limit))
        items = [
            {
                "sampleIndex": index,
                "recordId": str(self._records[index]["recordId"]),
                **self._public_row(self._records[index], audit=audit),
            }
            for index in range(offset, stop)
        ]
        return {
            "format": API_FORMAT,
            "offset": offset,
            "limit": limit,
            "total": len(self._records),
            "completed": len(self._records),
            "records": items,
        }

    def status(self) -> dict[str, Any]:
        meta = self._payload["meta"]
        model = self._payload["model"]
        summary = self._payload["summary"]
        native = self._metric_view(summary["native"])
        strict = self._metric_view(summary["strict"])
        updated_at = _iso_timestamp(self.evidence_path.stat().st_mtime)
        checkpoint = str(model["checkpoint"])
        latest = self.record(len(self._records) - 1, audit=False, include_signal=False)
        return {
            "format": API_FORMAT,
            "source": "WECG-L3 complete Chapman frozen-test native stream",
            "transport": "read-only WECG evidence + real Lead II previews",
            "state": "complete",
            "completed": len(self._records),
            "expected": len(self._records),
            "progress": 1.0,
            "etaSeconds": 0.0,
            "heartbeatAgeS": None,
            "updatedAt": updated_at,
            "metricsAreFinal": True,
            "metricsAsOf": len(self._records),
            "freshAvailable": False,
            "waveformPreviewAvailable": True,
            "lastRecord": latest,
            "processedIndices": list(range(len(self._records))),
            "heartbeat": {
                "state": "complete",
                "completed": len(self._records),
                "expected": len(self._records),
                "oneNativeShotPerPatient": True,
            },
            "summary": {
                "complete": True,
                "completed": len(self._records),
                "expected": len(self._records),
                "claimBoundary": str(summary.get("claim_boundary", "")),
                "observed": native,
                "strict": strict,
                "compiledVsStrict": {
                    "prediction_agreement": float(summary["mean_prediction_agreement"])
                },
                "baselineNative": None,
                "candidateVsBaseline": None,
                "strictToNative": None,
                "nativeMinusStrictCorrect": native["correct"] - strict["correct"],
                "gazelleLatencyS": float(model["gazelleLatencyS"]),
            },
            "fakeSummary": {
                "complete": True,
                "completed": len(self._records),
                "expected": len(self._records),
                "strict": strict,
                "parityGates": {"all": True},
                "claimBoundary": "strict uint4 reference; not a native measurement",
            },
            "contract": {
                "selectionFrozenBeforeTestReplay": True,
                "modelName": str(model["name"]),
                "candidate": {
                    "variant": "l3",
                    "checkpoint": checkpoint,
                    "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                    "decision_threshold": float(model["decisionThreshold"]),
                    "input_bits": int(model["inputBits"]),
                },
                "data": {"records": len(self._records), "manifest": _relative(self.manifest_path)},
                "execution": {
                    "backend": "ltsim",
                    "batch_size": 1,
                    "one_native_shot_per_patient": True,
                    "turnaround_parallelism": int(summary.get("process_parallelism", 1)),
                },
                "resources": {
                    "trainable_parameters": int(model["params"]),
                    "trainable_optical_macs": int(model["opticalMacs"]),
                    "learned_mvm_count": int(model["mvmCount"]),
                    "optical_linear_ratio": float(model["opticalRatio"]),
                    "electronic_matrix_macs": int(model["electronicMatrixMacs"]),
                    "gazelle_latency_s": float(model["gazelleLatencyS"]),
                    "mvm_shapes": model["mvmShapes"],
                },
                "training": {
                    "teacherDistillation": True,
                    "fixedUint4QAT": True,
                    "gazelleTwinFineTuning": True,
                    "deploymentNativeShotsPerPatient": 1,
                },
            },
            "files": {
                "heartbeat": {"path": _relative(self.evidence_path), "available": True, "updatedAt": updated_at},
                "summary": {"path": _relative(self.evidence_path), "available": True},
                "progress": {"path": _relative(self.evidence_path), "available": True, "records": len(self._records)},
                "contract": {"path": checkpoint, "available": (REPO_ROOT / checkpoint).is_file()},
            },
            "meta": meta,
        }


class ECGFrontendHandler(SimpleHTTPRequestHandler):
    server_version = "WECGFrontend/1.0"

    def __init__(self, *args: Any, directory: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    @property
    def repository(self) -> OfficialTestRepository:
        return self.server.repository  # type: ignore[attr-defined]

    @property
    def live_runner(self) -> LiveNativeRunner | None:
        return self.server.live_runner  # type: ignore[attr-defined]

    def _send_json(self, payload: Mapping[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _api_error(self, status: HTTPStatus, message: str) -> None:
        self._send_json(
            {"format": API_FORMAT, "error": status.phrase, "message": message},
            status,
        )

    def _read_json_body(self, *, max_bytes: int = 16_384) -> dict[str, Any]:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("invalid Content-Length") from error
        if not 0 < content_length <= max_bytes:
            raise ValueError(f"request body must contain 1..{max_bytes} bytes")
        payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    @staticmethod
    def _int_query(query: Mapping[str, list[str]], name: str, default: int) -> int:
        try:
            return int(query.get(name, [str(default)])[0])
        except ValueError as error:
            raise ValueError(f"query parameter {name!r} must be an integer") from error

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler contract
        parsed = urlparse(self.path)
        api_path = parsed.path
        if api_path.startswith("/ecg_frontend/api/"):
            api_path = api_path[len("/ecg_frontend") :]
        if not api_path.startswith("/api/"):
            super().do_GET()
            return
        query = parse_qs(parsed.query)
        try:
            if api_path == "/api/health":
                if self.live_runner is None:
                    self._send_json({"format": API_FORMAT, "ok": True, "readOnly": True})
                else:
                    live = self.live_runner.status()
                    self._send_json(
                        {
                            "format": API_FORMAT,
                            "ok": True,
                            "readOnly": False,
                            "frozenResultsReadOnly": True,
                            "liveNativeEnabled": True,
                            "liveNative": live,
                        }
                    )
                return
            if api_path == "/api/live/status":
                if self.live_runner is None:
                    self._api_error(HTTPStatus.NOT_FOUND, "live native mode is disabled")
                else:
                    self._send_json(
                        {"format": API_FORMAT, "liveNative": self.live_runner.status()}
                    )
                return
            if api_path == "/api/live/full/status":
                if self.live_runner is None:
                    self._api_error(HTTPStatus.NOT_FOUND, "live native mode is disabled")
                else:
                    self._send_json(
                        {"format": API_FORMAT, "full": self.live_runner.full_status()}
                    )
                return
            if api_path == "/api/official/status":
                self._send_json(self.repository.status())
                return
            if api_path == "/api/official/records":
                offset = self._int_query(query, "offset", 0)
                limit = self._int_query(query, "limit", 25)
                if not 1 <= limit <= 200:
                    raise ValueError("query parameter 'limit' must lie in [1, 200]")
                audit = query.get("view", ["blind"])[0] == "audit"
                self._send_json(self.repository.records(offset, limit, audit=audit))
                return
            if api_path == "/api/official/record":
                index = self._int_query(query, "index", -1)
                audit = query.get("view", ["blind"])[0] == "audit"
                payload = self.repository.record(index, audit=audit, include_signal=True)
                self._send_json({"format": API_FORMAT, "record": payload})
                return
            self._api_error(HTTPStatus.NOT_FOUND, "unknown ECG frontend API endpoint")
        except (BrokenPipeError, ConnectionResetError):
            return
        except (IndexError, KeyError) as error:
            self._api_error(HTTPStatus.NOT_FOUND, str(error))
        except (OSError, ValueError) as error:
            self._api_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler contract
        parsed = urlparse(self.path)
        api_path = parsed.path
        if api_path.startswith("/ecg_frontend/api/"):
            api_path = api_path[len("/ecg_frontend") :]
        live_paths = {
            "/api/live/infer",
            "/api/live/worker/start",
            "/api/live/worker/stop",
            "/api/live/full/prewarm",
            "/api/live/full/start",
            "/api/live/full/stop",
        }
        if api_path not in live_paths:
            self._api_error(HTTPStatus.NOT_FOUND, "unknown ECG frontend API endpoint")
            return
        if self.live_runner is None:
            self._api_error(HTTPStatus.SERVICE_UNAVAILABLE, "live native mode is disabled")
            return
        try:
            if api_path == "/api/live/worker/start":
                self._read_json_body()
                self._send_json(self.live_runner.start_worker(self.repository))
                return
            if api_path == "/api/live/worker/stop":
                self._read_json_body()
                self._send_json(self.live_runner.stop_worker())
                return
            if api_path == "/api/live/full/start":
                self._read_json_body()
                self._send_json(self.live_runner.start_full(self.repository))
                return
            if api_path == "/api/live/full/prewarm":
                self._read_json_body()
                self._send_json(self.live_runner.prewarm_full(self.repository))
                return
            if api_path == "/api/live/full/stop":
                self._read_json_body()
                self._send_json(self.live_runner.stop_full())
                return
            payload = self._read_json_body()
            if "index" not in payload:
                raise ValueError("live inference requires a zero-based record index")
            index = int(payload["index"])
            self._send_json(self.live_runner.infer(index, self.repository))
        except (BrokenPipeError, ConnectionResetError):
            return
        except LiveNativeBusy as error:
            self._api_error(HTTPStatus.CONFLICT, str(error))
        except (IndexError, KeyError) as error:
            self._api_error(HTTPStatus.NOT_FOUND, str(error))
        except (OSError, RuntimeError, TimeoutError, ValueError) as error:
            self._api_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))

    def end_headers(self) -> None:
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def log_message(self, format: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")


class ECGFrontendHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        repository: OfficialTestRepository,
        live_runner: LiveNativeRunner | None = None,
    ) -> None:
        self.repository = repository
        self.live_runner = live_runner
        super().__init__(server_address, ECGFrontendHandler)

    def server_close(self) -> None:
        if self.live_runner is not None and hasattr(self.live_runner, "stop_full"):
            try:
                self.live_runner.stop_full()
            except (LiveNativeBusy, OSError, RuntimeError, TimeoutError):
                pass
        if self.live_runner is not None and hasattr(self.live_runner, "stop_worker"):
            try:
                self.live_runner.stop_worker()
            except (LiveNativeBusy, OSError, RuntimeError, TimeoutError):
                pass
        super().server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--stale-after", type=float, default=8.0)
    parser.add_argument("--preview-samples", type=int, default=500)
    parser.add_argument("--enable-live-native", action="store_true")
    parser.add_argument("--live-session-root", type=Path, default=DEFAULT_LIVE_SESSION_ROOT)
    parser.add_argument("--live-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--live-features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument(
        "--live-python-bin",
        type=Path,
        default=PREFERRED_HOST_PYTHON if PREFERRED_HOST_PYTHON.is_file() else Path(os.sys.executable),
    )
    parser.add_argument("--live-docker-image", default="ltsim:ccic")
    parser.add_argument("--live-cpu-threads", type=int, default=8)
    parser.add_argument("--live-timeout", type=float, default=240.0)
    parser.add_argument("--live-cpuset-cpus", default="")
    parser.add_argument(
        "--live-full-processes",
        type=int,
        default=32,
        help="independent LTsim processes used only by the full-test button",
    )
    parser.add_argument(
        "--live-full-threads-per-process",
        type=int,
        default=1,
        help="host threads per full-test LTsim process (competition default: 1)",
    )
    parser.add_argument(
        "--live-preflight-records",
        type=int,
        nargs="*",
        default=(2, 3),
        help="one-based test numbers whose fake parity is prepared before serving",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 <= args.port <= 65535:
        raise ValueError("port must lie in [0, 65535]")
    repository = OfficialTestRepository(
        run_dir=args.run_dir,
        manifest=args.manifest,
        cache_dir=args.cache_dir,
        stale_after_s=args.stale_after,
        preview_samples=args.preview_samples,
    )
    live_runner = None
    if args.enable_live_native:
        live_runner = LiveNativeRunner(
            LiveNativeConfig(
                repo_root=REPO_ROOT,
                checkpoint=args.live_checkpoint,
                features=args.live_features,
                session_root=args.live_session_root,
                python_bin=args.live_python_bin,
                docker_image=args.live_docker_image,
                cpu_threads=args.live_cpu_threads,
                timeout_s=args.live_timeout,
                cpuset_cpus=args.live_cpuset_cpus,
                full_processes=args.live_full_processes,
                full_threads_per_process=args.live_full_threads_per_process,
            )
        )
        if any(number < 1 for number in args.live_preflight_records):
            raise ValueError("live preflight record numbers are one-based and must be positive")
        prepared = live_runner.prepare_many(
            [number - 1 for number in args.live_preflight_records], repository
        )
        print(json.dumps({"livePreflight": prepared}, ensure_ascii=False, indent=2), flush=True)
    snapshot = repository.status()
    try:
        server = ECGFrontendHTTPServer((args.host, args.port), repository, live_runner)
    except OSError as error:
        raise SystemExit(
            f"[FAIL] cannot listen on {args.host}:{args.port}: {error}. "
            "Choose another ECG_DEMO_PORT or check the WSL network configuration."
        ) from error
    address, port = server.server_address[:2]
    mode = "live-native enabled" if live_runner is not None else "read-only"
    print(
        f"WECG-L3 ECG frontend: http://{address}:{port}/ "
        f"({snapshot['completed']}/{snapshot['expected']}, {snapshot['state']}, {mode})",
        flush=True,
    )
    if live_runner is not None:
        print(
            json.dumps({"liveNative": live_runner.status()}, ensure_ascii=False, indent=2),
            flush=True,
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping ECG frontend server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
