from __future__ import annotations

import json
import math
from pathlib import Path
from threading import Thread
import time
from urllib.request import ProxyHandler, Request, build_opener

from ecg_frontend.live_native import LiveNativeConfig, LiveNativeRunner
from ecg_frontend.server import ECGFrontendHTTPServer, OfficialTestRepository
from tools.run_ecg_wecg_live_full_parallel import build_status, public_worker_state


FRONTEND = Path(__file__).resolve().parent


def test_repository_exposes_complete_wecg_l3_native_stream() -> None:
    repository = OfficialTestRepository()
    status = repository.status()

    assert status["format"] == "wecg_frontend_api_v1"
    assert status["expected"] == 1537
    assert status["completed"] == status["expected"] == 1537
    assert status["state"] == "complete"
    assert status["metricsAreFinal"] is True
    assert status["contract"]["modelName"] == "WECG-L3"
    assert status["contract"]["candidate"]["checkpoint"].endswith(
        "wecg_twin_tailrisk_20260720/l3/best.pt"
    )
    assert status["contract"]["candidate"]["checkpoint_sha256"] == (
        "890c0dedde017dfc10bb0efc315d246ebcd6aaf1b7414df6e393f071ee7796bb"
    )
    assert status["contract"]["selectionFrozenBeforeTestReplay"] is True
    assert status["contract"]["execution"]["batch_size"] == 1
    assert status["contract"]["execution"]["one_native_shot_per_patient"] is True
    assert status["files"]["heartbeat"]["path"].endswith(
        "assets/wecg-l3-native-test.json"
    )
    assert status["files"]["summary"]["path"].endswith(
        "assets/wecg-l3-native-test.json"
    )
    assert status["summary"]["observed"]["correct"] == 1455
    assert status["summary"]["strict"]["correct"] == 1447
    assert math.isclose(
        status["summary"]["observed"]["accuracy"],
        1455 / 1537,
        rel_tol=0,
        abs_tol=1e-15,
    )
    assert math.isclose(
        status["summary"]["observed"]["sensitivity"],
        259 / 267,
        abs_tol=1e-15,
    )
    assert math.isclose(
        status["summary"]["observed"]["specificity"],
        1196 / 1270,
        abs_tol=1e-15,
    )
    assert math.isclose(
        status["summary"]["observed"]["macro_f1"],
        0.9150943142010239,
        abs_tol=1e-15,
    )
    assert status["summary"]["candidateVsBaseline"] is None
    assert status["summary"]["nativeMinusStrictCorrect"] == 8
    assert "wallTime" not in status["summary"]
    assert math.isclose(status["summary"]["gazelleLatencyS"], 0.18102044, abs_tol=1e-15)
    assert status["contract"]["resources"]["trainable_parameters"] == 11769
    assert status["contract"]["resources"]["learned_mvm_count"] == 5
    assert status["fakeSummary"]["parityGates"]["all"] is True
    assert len(repository.progress_rows()) == 1537


def test_record_api_uses_real_lead_ii_and_keeps_live_view_blind() -> None:
    repository = OfficialTestRepository()
    blind = repository.record(0, audit=False)
    audit = repository.record(0, audit=True)

    assert blind["recordId"] == "JS00001"
    assert blind["processed"] is True
    assert blind["waveformAvailable"] is True
    assert len(blind["signal"]) == 500
    assert blind["inputSamples"] == 2500
    assert blind["sampleRateHz"] == 250
    assert blind["batchSize"] == 1
    assert blind["nativeShots"] == 1
    assert "target" not in blind and "observedCorrect" not in blind
    assert audit["target"] in {0, 1}
    assert isinstance(audit["observedCorrect"], bool)
    assert audit["recordId"] == blind["recordId"]


def test_http_server_is_read_only_and_serves_status_and_blind_record() -> None:
    server = ECGFrontendHTTPServer(("127.0.0.1", 0), OfficialTestRepository())
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"http://{host}:{port}/api/health", timeout=5) as response:
            health = json.load(response)
        with opener.open(f"http://{host}:{port}/api/official/status", timeout=5) as response:
            status = json.load(response)
        with opener.open(
            f"http://{host}:{port}/api/official/record?index=0&view=blind",
            timeout=5,
        ) as response:
            record = json.load(response)["record"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert health == {
        "format": "wecg_frontend_api_v1",
        "ok": True,
        "readOnly": True,
    }
    assert status["expected"] == 1537
    assert record["recordId"] == "JS00001"
    assert len(record["signal"]) == 500
    assert "target" not in record


def test_opt_in_live_endpoint_returns_fresh_blind_one_shot() -> None:
    class StubLiveRunner:
        def __init__(self):
            self.ready = False
            self.full_state = "idle"

        def full_status(self):
            ready = self.full_state in {"ready", "starting", "running", "complete"}
            return {
                "format": "wecg_live_full_parallel_status_v1",
                "state": self.full_state,
                "completed": 1537 if self.full_state == "complete" else 0,
                "expected": 1537,
                "processParallelism": 32,
                "threadsPerProcess": 1,
                "readyWorkers": 32 if ready else 0,
                "workerCount": 32,
                "poolReady": self.full_state == "ready",
                "startReleased": self.full_state in {"starting", "running", "complete"},
                "batchSize": 1,
                "nativeShotsPerRecord": 1,
                "turnaroundOnly": True,
            }

        def status(self):
            return {
                "configured": True,
                "available": True,
                "busy": False,
                "checks": {"stub": True},
                "workerReady": self.ready,
                "worker": {
                    "state": "ready" if self.ready else "stopped",
                    "ready": self.ready,
                    "modelResident": self.ready,
                    "workerId": "stub-worker" if self.ready else None,
                },
                "full": self.full_status(),
            }

        def start_worker(self, repository):
            assert len(repository.record_ids()) == 1537
            self.ready = True
            return {"started": True, "worker": self.status()["worker"]}

        def stop_worker(self):
            self.ready = False
            return {"stopped": True, "worker": self.status()["worker"]}

        def start_full(self, repository):
            assert len(repository.record_ids()) == 1537
            assert self.full_state == "ready"
            self.ready = False
            self.full_state = "complete"
            return {
                "started": True,
                "worker": self.status()["worker"],
                "full": self.full_status(),
            }

        def prewarm_full(self, repository):
            assert len(repository.record_ids()) == 1537
            self.ready = False
            self.full_state = "ready"
            return {
                "started": True,
                "prewarm": True,
                "worker": self.status()["worker"],
                "full": self.full_status(),
            }

        def stop_full(self):
            was_running = self.full_state in {"prewarming", "ready", "starting", "running"}
            self.full_state = "cancelled" if was_running else self.full_state
            return {"stopped": was_running, "full": self.full_status()}

        def infer(self, index, repository):
            preview = repository.record(index, audit=False, include_signal=True)
            return {
                "format": "wecg_live_native_result_v1",
                "record": {
                    **preview,
                    "processed": True,
                    "backend": "ltsim",
                    "batchSize": 1,
                    "nativeShots": 1,
                    "observedPrediction": 1,
                    "observedScore": 0.91,
                    "observedMargin": 2.31,
                    "strictPrediction": 1,
                    "strictScore": 0.90,
                    "strictMargin": 2.20,
                    "predictionAgreement": True,
                    "elapsedS": 1.8,
                    "liveSessionId": "stub-live-session",
                },
                "session": {
                    "id": "stub-live-session",
                    "batchSize": 1,
                    "nativeShots": 1,
                    "freshNative": True,
                },
            }

    runner = StubLiveRunner()
    server = ECGFrontendHTTPServer(
        ("127.0.0.1", 0), OfficialTestRepository(), runner
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"http://{host}:{port}/api/health", timeout=5) as response:
            health = json.load(response)
        start_request = Request(
            f"http://{host}:{port}/api/live/worker/start",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(start_request, timeout=5) as response:
            worker_start = json.load(response)
        request = Request(
            f"http://{host}:{port}/api/live/infer",
            data=json.dumps({"index": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(request, timeout=5) as response:
            payload = json.load(response)
        full_prewarm_request = Request(
            f"http://{host}:{port}/api/live/full/prewarm",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(full_prewarm_request, timeout=5) as response:
            full_prewarm = json.load(response)
        full_start_request = Request(
            f"http://{host}:{port}/api/live/full/start",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(full_start_request, timeout=5) as response:
            full_start = json.load(response)
        with opener.open(
            f"http://{host}:{port}/api/live/full/status", timeout=5
        ) as response:
            full_status = json.load(response)["full"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert health["readOnly"] is False
    assert health["frozenResultsReadOnly"] is True
    assert health["liveNativeEnabled"] is True
    assert worker_start["worker"]["ready"] is True
    assert payload["format"] == "wecg_live_native_result_v1"
    assert payload["record"]["recordId"] == "JS00007"
    assert payload["record"]["batchSize"] == 1
    assert payload["record"]["nativeShots"] == 1
    assert payload["record"]["backend"] == "ltsim"
    assert "target" not in payload["record"]
    assert full_prewarm["full"]["state"] == "ready"
    assert full_prewarm["full"]["readyWorkers"] == 32
    assert full_prewarm["full"]["poolReady"] is True
    assert full_start["full"]["processParallelism"] == 32
    assert full_start["full"]["threadsPerProcess"] == 1
    assert full_status["state"] == "complete"
    assert full_status["batchSize"] == 1
    assert full_status["nativeShotsPerRecord"] == 1


def test_frontend_copy_separates_modes_and_has_no_fake_localization_claim() -> None:
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    script = (FRONTEND / "app.js").read_text(encoding="utf-8")
    readme = (FRONTEND / "README.md").read_text(encoding="utf-8")

    assert "单导联连续监测适合可穿戴设备、家庭与基层筛查" in html
    assert "减少原始波形的持续上传" in html
    assert "完整结果回放" in html and "fresh native" in html
    assert "现场 native · 单条至全量" in html
    assert "启动 LTsim" in html and 'data-count="all"' in html
    assert "resultFingerprint" in script and "现场生成 · proof" in script
    assert "bs=1、one-shot" in html
    assert "训练期充分优化，部署图保持简洁" in html
    assert "队员 1" in html and "队员 2" in html and "队员 3" in html
    assert "summary.complete = true" in html
    assert "11,769 参数 · 5 次 LTsim MVM" in html
    assert "fullWarmButton" in html and "预热全量池" in html
    assert 'data-count="all"' in html
    assert "toggleFullPrewarm" in script and '"prewarm"' in script
    assert "liveFullStatusPoll" in script
    assert "renderFullLiveRecord" in script and "latestRecord" in script
    assert "roi" not in html.lower()
    assert "roi" not in script.lower()
    assert "物理芯片实测" in readme


def test_full_parallel_heartbeat_exposes_latest_blind_record(tmp_path) -> None:
    log_path = tmp_path / "worker.log"
    log_path.write_text(
        json.dumps(
            {
                "completed": 3,
                "expected": 48,
                "finished_at_ns": 123456789,
                "last_record": {
                    "record_id": "JS00014",
                    "strict_score": 0.16,
                    "strict_prediction": 0,
                    "observed_score": 0.15,
                    "observed_prediction": 0,
                    "prediction_agreement": True,
                    "elapsed_s": 1.2,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    worker = public_worker_state(
        index=2,
        expected=48,
        process=None,
        log_path=log_path,
        output_path=tmp_path / "missing.json",
        container_name="stub-container",
        global_indices={"JS00014": 3},
    )
    status = build_status(
        state="running",
        run_id="stub-run",
        run_dir=tmp_path,
        expected=1537,
        processes=32,
        threads_per_process=1,
        workers=[worker],
        started_at="2026-07-21T00:00:00+08:00",
        started_clock=time.perf_counter(),
    )

    assert status["completed"] == 3
    assert status["latestRecord"]["sampleIndex"] == 3
    assert status["latestRecord"]["recordId"] == "JS00014"
    assert status["latestRecord"]["observedScore"] == 0.15
    assert "target" not in status["latestRecord"]
    assert status["recentRecords"] == [status["latestRecord"]]


def test_full_parallel_worker_can_wait_ready_without_consuming_a_record(tmp_path) -> None:
    ready_path = tmp_path / "ready" / "worker_00.json"
    ready_path.parent.mkdir()
    ready_path.write_text('{"format":"wecg_ltsim_pool_worker_ready_v1"}\n', encoding="utf-8")
    worker = public_worker_state(
        index=0,
        expected=10,
        process=None,
        log_path=tmp_path / "missing.log",
        output_path=tmp_path / "missing.json",
        container_name="ready-container",
        global_indices={},
        ready_path=ready_path,
        start_released=False,
    )
    status = build_status(
        state="ready",
        run_id="ready-run",
        run_dir=tmp_path,
        expected=10,
        processes=1,
        threads_per_process=4,
        workers=[worker],
        started_at="2026-07-22T00:00:00+08:00",
        started_clock=time.perf_counter(),
        start_released=False,
    )

    assert worker["state"] == "ready"
    assert worker["completed"] == 0
    assert status["readyWorkers"] == 1
    assert status["poolReady"] is True
    assert status["startReleased"] is False


def test_ready_full_pool_start_releases_shared_go_signal(tmp_path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    run_dir = repo_root / "sessions" / "full_runs" / "ready-run"
    run_dir.mkdir(parents=True)
    runner = LiveNativeRunner(
        LiveNativeConfig(
            repo_root=repo_root,
            checkpoint=repo_root / "checkpoint.pt",
            features=repo_root / "features.npz",
            session_root=repo_root / "sessions",
            python_bin=repo_root / "python",
            full_processes=24,
            full_threads_per_process=1,
        )
    )

    class RunningProcess:
        @staticmethod
        def poll():
            return None

    runner._full_process = RunningProcess()  # type: ignore[assignment]
    runner._full_dir = run_dir
    runner._full_id = "ready-run"

    def fake_full_status():
        released = (run_dir / "control/start.signal").is_file()
        return {
            "state": "starting" if released else "ready",
            "poolReady": not released,
            "startReleased": released,
            "processParallelism": 24,
            "threadsPerProcess": 1,
        }

    monkeypatch.setattr(runner, "full_status", fake_full_status)
    monkeypatch.setattr(
        runner,
        "_worker_status",
        lambda: {"state": "stopped", "ready": False},
    )

    result = runner.start_full(object())  # repository is already captured by the pool

    assert result["released"] is True
    assert result["reused"] is True
    assert result["full"]["state"] == "starting"
    assert (run_dir / "control/start.signal").is_file()


def test_offline_payload_is_complete_one_shot_wecg_l3_data() -> None:
    payload = json.loads(
        (FRONTEND / "assets/wecg-l3-native-test.json").read_text(encoding="utf-8")
    )
    assert payload["format"] == "wecg_l3_dynamic_video_evidence_v1"
    assert len(payload["records"]) == 1537
    assert payload["model"]["name"] == "WECG-L3"
    assert payload["model"]["params"] == 11769
    assert payload["model"]["mvmCount"] == 5
    assert payload["model"]["opticalRatio"] == 1.0
    assert payload["summary"]["native"]["correct"] == 1455
    assert payload["summary"]["strict"]["correct"] == 1447
    assert payload["meta"]["batchSize"] == 1
    assert payload["meta"]["deploymentNativeShotsPerPatient"] == 1
    assert all(len(record["signalQ16B64"]) == 1336 for record in payload["records"])


def test_training_video_timeline_is_independent_and_exactly_250_seconds() -> None:
    timeline = json.loads(
        (FRONTEND / "training_timeline.json").read_text(encoding="utf-8")
    )
    assert timeline["durationSeconds"] == 250
    assert timeline["introHoldSeconds"] == 1
    assert timeline["outroHoldSeconds"] == 2
    assert timeline["narration"] is True
    assert timeline["scenes"][0]["start"] == 0
    assert timeline["scenes"][-1]["end"] == 250
    assert all(
        left["end"] == right["start"]
        for left, right in zip(timeline["scenes"], timeline["scenes"][1:])
    )
    rendered = json.dumps(timeline, ensure_ascii=False).lower()
    assert all("点击" not in scene["body"] for scene in timeline["scenes"])
    assert "one-shot" in rendered
    assert "one-shot deployment" in rendered
