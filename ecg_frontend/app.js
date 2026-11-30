(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const FROZEN_SOURCE = window.RhythmTailFrontendData;
  const OFFICIAL_THRESHOLD_FALLBACK = 0.385;
  const OFFICIAL_EXPECTED = 1537;
  const STATUS_POLL_MS = 2000;
  const OFFICIAL_SHAPES = [
    [1, 64, 71, 20],
    [1, 32, 101, 32],
    [1, 32, 97, 40],
    [1, 1, 81, 48],
    [1, 1, 49, 1],
  ];

  function decodeSignal(record) {
    if (Array.isArray(record?.signal)) return record.signal;
    if (!record?.signalQ16B64) return null;
    if (Array.isArray(record._decodedSignal)) return record._decodedSignal;
    const binary = atob(record.signalQ16B64);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
    const view = new DataView(bytes.buffer);
    const scale = Number(FROZEN_SOURCE?.meta?.signalScaleMv || 0.0005);
    const signal = new Array(bytes.byteLength / 2);
    for (let index = 0; index < signal.length; index += 1) {
      signal[index] = view.getInt16(index * 2, true) * scale;
    }
    record._decodedSignal = signal;
    return signal;
  }

  const idleSignal = decodeSignal(FROZEN_SOURCE?.records?.[0]) || [];

  async function fetchResource(url, type = "json", timeoutMs = 4000, requestInit = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const requestUrl = new URL(url, window.location.href);
      requestUrl.searchParams.set("_", String(Date.now()));
      const response = await fetch(requestUrl, {
        ...requestInit,
        cache: "no-store",
        signal: controller.signal,
      });
      if (!response.ok) {
        let detail = "";
        try {
          const payload = await response.json();
          detail = payload.message ? ` · ${payload.message}` : "";
        } catch (_error) { /* response body is optional */ }
        throw new Error(`${response.status} ${response.statusText}${detail}`);
      }
      const value = type === "text" ? await response.text() : await response.json();
      return {
        value,
        updatedAt: response.headers.get("last-modified"),
      };
    } finally {
      clearTimeout(timer);
    }
  }

  function scoreToLogit(value) {
    const score = clamp(Number(value), 1e-8, 1 - 1e-8);
    return Math.log(score / (1 - score));
  }

  function offlineRow(row, audit = false, includeSignal = false) {
    if (!row) return null;
    const result = {
      sampleIndex: Number(row.sampleIndex),
      recordId: String(row.recordId),
      processed: true,
      backend: row.backend || "ltsim",
      batchSize: 1,
      nativeShots: 1,
      observedPrediction: Number(row.observedPrediction),
      observedScore: Number(row.observedScore),
      observedMargin: Number.isFinite(Number(row.observedMargin))
        ? Number(row.observedMargin) : scoreToLogit(row.observedScore),
      strictPrediction: Number(row.strictPrediction),
      strictScore: Number(row.strictScore),
      strictMargin: Number.isFinite(Number(row.strictMargin))
        ? Number(row.strictMargin) : scoreToLogit(row.strictScore),
      predictionAgreement: row.predictionAgreement == null
        ? Number(row.observedPrediction) === Number(row.strictPrediction)
        : Boolean(row.predictionAgreement),
    };
    if (audit) {
      result.target = Number(row.target);
      result.observedCorrect = Boolean(row.observedCorrect);
      result.strictCorrect = Boolean(row.strictCorrect);
    }
    if (includeSignal) {
      result.signal = decodeSignal(row);
      result.waveformAvailable = Array.isArray(result.signal);
      result.sampleRateHz = Number(FROZEN_SOURCE?.meta?.sampleRateHz || 250);
      result.inputSamples = Number(FROZEN_SOURCE?.meta?.inputSamples || 2500);
      result.durationSeconds = Number(FROZEN_SOURCE?.meta?.durationSeconds || 10);
      result.previewSamples = Number(FROZEN_SOURCE?.meta?.previewSamples || 500);
      const finite = (result.signal || []).filter(Number.isFinite);
      result.minMv = Number.isFinite(Number(row.minMv)) ? Number(row.minMv) : Math.min(...finite);
      result.maxMv = Number.isFinite(Number(row.maxMv)) ? Number(row.maxMv) : Math.max(...finite);
      result.rmsMv = Number.isFinite(Number(row.rmsMv)) ? Number(row.rmsMv)
        : Math.sqrt(finite.reduce((sum, value) => sum + value * value, 0) / Math.max(finite.length, 1));
      result.peakToPeakMv = Number.isFinite(Number(row.peakToPeakMv)) ? Number(row.peakToPeakMv)
        : result.maxMv - result.minMv;
    }
    return result;
  }

  class OfficialClient {
    constructor() {
      this.apiBase = new URL("./api/official/", window.location.href);
      this.apiAvailable = null;
      this.catalog = null;
      this.catalogCompleted = -1;
      this.lastStatus = null;
      this.liveNativeEnabled = false;
      this.liveNativeAvailable = false;
      this.liveNativeStatus = null;
      this.liveWorkerReady = false;
      this.liveFullStatus = null;
      this.livePreflighted = new Set();
    }

    async health() {
      const result = await fetchResource(new URL("./api/health", window.location.href));
      const health = result.value;
      this.liveNativeEnabled = Boolean(health.liveNativeEnabled);
      this.liveNativeStatus = health.liveNative || null;
      this.liveNativeAvailable = Boolean(health.liveNative?.available);
      this.liveWorkerReady = Boolean(health.liveNative?.workerReady);
      this.liveFullStatus = health.liveNative?.full || null;
      this.livePreflighted = new Set(
        (health.liveNative?.preflightedTestNumbers || []).map(Number),
      );
      return health;
    }

    async liveStatus() {
      if (!this.liveNativeEnabled) throw new Error("现场 native 服务未启用");
      const result = await fetchResource(new URL("./api/live/status", window.location.href));
      this.liveNativeStatus = result.value.liveNative || null;
      this.liveNativeAvailable = Boolean(this.liveNativeStatus?.available);
      this.liveWorkerReady = Boolean(this.liveNativeStatus?.workerReady);
      this.liveFullStatus = this.liveNativeStatus?.full || this.liveFullStatus;
      return this.liveNativeStatus;
    }

    async liveWorker(action) {
      if (!this.liveNativeEnabled) throw new Error("现场 native 服务未启用");
      const result = await fetchResource(
        new URL(`./api/live/worker/${action}`, window.location.href),
        "json",
        245000,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: "{}",
        },
      );
      const worker = result.value.worker || null;
      this.liveWorkerReady = Boolean(worker?.ready);
      if (this.liveNativeStatus) {
        this.liveNativeStatus.worker = worker;
        this.liveNativeStatus.workerReady = this.liveWorkerReady;
      }
      return result.value;
    }

    async liveInfer(index) {
      if (!this.liveNativeEnabled) throw new Error("现场 native 服务未启用");
      const result = await fetchResource(
        new URL("./api/live/infer", window.location.href),
        "json",
        245000,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ index: Number(index) }),
        },
      );
      return result.value;
    }

    async liveFullStatusPoll() {
      if (!this.liveNativeEnabled) throw new Error("现场 native 服务未启用");
      const result = await fetchResource(
        new URL("./api/live/full/status", window.location.href),
        "json",
        10000,
      );
      this.liveFullStatus = result.value.full || null;
      if (this.liveNativeStatus) this.liveNativeStatus.full = this.liveFullStatus;
      return this.liveFullStatus;
    }

    async liveFull(action) {
      if (!this.liveNativeEnabled) throw new Error("现场 native 服务未启用");
      const result = await fetchResource(
        new URL(`./api/live/full/${action}`, window.location.href),
        "json",
        30000,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: "{}",
        },
      );
      this.liveFullStatus = result.value.full || this.liveFullStatus;
      if (this.liveNativeStatus) this.liveNativeStatus.full = this.liveFullStatus;
      if (result.value.worker) {
        this.liveWorkerReady = Boolean(result.value.worker.ready);
        if (this.liveNativeStatus) this.liveNativeStatus.worker = result.value.worker;
      }
      return result.value;
    }

    async api(path) {
      const result = await fetchResource(new URL(path, this.apiBase));
      this.apiAvailable = true;
      return result.value;
    }

    async status() {
      if (this.apiAvailable !== false) {
        try {
          const status = await this.api("status");
          status.transport = "read-only API + Lead II cache";
          this.lastStatus = status;
          return status;
        } catch (error) {
          this.apiAvailable = false;
          console.warn("WECG-L3 read-only API unavailable; using the complete offline payload.", error);
        }
      }
      const status = this.offlineStatus();
      this.lastStatus = status;
      return status;
    }

    offlineStatus() {
      const data = FROZEN_SOURCE;
      if (data?.format !== "wecg_l3_dynamic_video_evidence_v1") {
        throw new Error("完整 WECG-L3 测试结果不可用");
      }
      const results = data.summary;
      const model = data.model;
      const expected = Number(data.meta.splitRecords);
      const completed = Number(results.native.samples);
      const last = data.records[data.records.length - 1];
      const metricView = (source) => {
        const tp = Number(source.tp); const tn = Number(source.tn);
        const fp = Number(source.fp); const fn = Number(source.fn);
        const samples = tp + tn + fp + fn;
        const sensitivity = tp / Math.max(tp + fn, 1);
        const specificity = tn / Math.max(tn + fp, 1);
        const positiveF1 = 2 * tp / Math.max(2 * tp + fp + fn, 1);
        const negativeF1 = 2 * tn / Math.max(2 * tn + fp + fn, 1);
        return {
          samples, correct: tp + tn, accuracy: (tp + tn) / Math.max(samples, 1),
          balanced_accuracy: (sensitivity + specificity) / 2,
          sensitivity, specificity, macro_f1: (positiveF1 + negativeF1) / 2,
          tp, tn, fp, fn,
        };
      };
      const native = metricView(results.native);
      const strict = metricView(results.strict);
      return {
        format: "wecg_frontend_offline_v1",
        transport: "FULL OFFLINE · 1,537 REAL TRACES",
        source: "WECG-L3 complete Chapman frozen-test native stream",
        state: "complete",
        completed,
        expected,
        progress: 1,
        etaSeconds: 0,
        heartbeatAgeS: null,
        updatedAt: null,
        metricsAreFinal: true,
        metricsAsOf: completed,
        freshAvailable: false,
        waveformPreviewAvailable: true,
        processedIndices: Array.from({ length: completed }, (_value, index) => index),
        lastRecord: {
          sampleIndex: Number(last.sampleIndex),
          recordId: last.recordId,
          processed: true,
          batchSize: 1,
          nativeShots: 1,
        },
        heartbeat: { state: "complete", completed, expected, oneNativeShotPerPatient: true },
        summary: {
          complete: true,
          completed,
          expected,
          claimBoundary: results.claim_boundary,
          observed: native,
          strict,
          compiledVsStrict: { prediction_agreement: results.mean_prediction_agreement },
          baselineNative: null,
          candidateVsBaseline: null,
          strictToNative: null,
          nativeMinusStrictCorrect: native.correct - strict.correct,
          gazelleLatencyS: model.gazelleLatencyS,
        },
        fakeSummary: {
          complete: true,
          completed,
          expected,
          strict,
          parityGates: { all: true },
        },
        contract: {
          selectionFrozenBeforeTestReplay: true,
          modelName: model.name,
          candidate: {
            variant: "l3",
            checkpoint: model.checkpoint,
            checkpoint_sha256: "890c0dedde017dfc10bb0efc315d246ebcd6aaf1b7414df6e393f071ee7796bb",
            decision_threshold: model.decisionThreshold,
            input_bits: model.inputBits,
          },
          data: { records: expected, manifest: "outputs/rhythmtail_lt/splits/chapman_test.txt" },
          execution: { batch_size: 1, one_native_shot_per_patient: true },
          resources: {
            trainable_parameters: model.params,
            trainable_optical_macs: model.opticalMacs,
            learned_mvm_count: model.mvmCount,
            optical_linear_ratio: model.opticalRatio,
            electronic_matrix_macs: model.electronicMatrixMacs,
            gazelle_latency_s: model.gazelleLatencyS,
          },
          training: {
            teacherDistillation: true,
            fixedUint4QAT: true,
            gazelleTwinFineTuning: true,
            deploymentNativeShotsPerPatient: 1,
          },
        },
        files: {
          heartbeat: { path: "offline merged heartbeat snapshots", available: true },
          summary: { path: "assets/wecg-l3-native-test.json", available: true },
          progress: { path: "offline merged native result stream", available: true },
          contract: { path: model.checkpoint, available: true },
        },
      };
    }

    ensureCatalog() {
      if (this.catalog) return this.catalog;
      if (FROZEN_SOURCE?.records?.length !== OFFICIAL_EXPECTED) {
        throw new Error("offline WECG-L3 catalog must contain 1,537 records");
      }
      this.catalog = FROZEN_SOURCE.records;
      this.catalogCompleted = this.catalog.length;
      return this.catalog;
    }

    async records(offset, limit, view = "blind") {
      if (this.apiAvailable !== false) {
        try {
          const query = new URLSearchParams({
            offset: String(offset),
            limit: String(limit),
            view,
          });
          return await this.api(`records?${query}`);
        } catch (error) {
          this.apiAvailable = false;
          console.warn("Falling back to static official record catalog.", error);
        }
      }
      const catalog = this.ensureCatalog();
      const start = clamp(offset, 0, catalog.length);
      const stop = Math.min(catalog.length, start + limit);
      const records = catalog.slice(start, stop).map((row) => offlineRow(row, view === "audit"));
      return {
        format: "wecg_frontend_offline_v1",
        offset: start,
        limit,
        total: catalog.length,
        completed: catalog.length,
        records,
      };
    }

    async record(index, view = "blind") {
      if (this.apiAvailable !== false) {
        try {
          const query = new URLSearchParams({ index: String(index), view });
          return (await this.api(`record?${query}`)).record;
        } catch (error) {
          this.apiAvailable = false;
          console.warn("Lead-II preview API unavailable; using offline real trace.", error);
        }
      }
      const catalog = this.ensureCatalog();
      const row = catalog[index];
      if (!row) throw new Error(`official record ${index + 1} is unavailable`);
      return offlineRow(row, view === "audit", true);
    }
  }

  const client = new OfficialClient();
  let batchCount = 1;
  let runMode = "replay";
  let running = false;
  let history = [];
  let currentIndex = 0;
  let replayCursor = 0;
  let runToken = 0;
  let latestStatus = null;
  let activeSignal = idleSignal;
  let browserIndex = 0;
  let liveCursor = 1;
  let browserToken = 0;
  let pollInFlight = false;
  let statusHasLogged = false;
  let workerActionPending = false;
  let fullPoolActionPending = false;
  let fullRenderedRecordKey = "";
  let signalAnimationToken = 0;

  function log(message, channel = "ENGINE") {
    const paragraph = document.createElement("p");
    const time = document.createElement("time");
    const label = document.createElement("b");
    const text = document.createElement("span");
    time.textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false });
    label.textContent = channel;
    text.textContent = message;
    paragraph.append(time, label, text);
    $("terminal").append(paragraph);
    while ($("terminal").children.length > 100) $("terminal").firstElementChild.remove();
    $("terminal").scrollTop = $("terminal").scrollHeight;
    console.info(`[WECG-L3 ${channel}] ${message}`);
  }

  function fitCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rectangle = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rectangle.width * dpr));
    const height = Math.max(1, Math.floor(rectangle.height * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    return { context: canvas.getContext("2d"), width: rectangle.width, height: rectangle.height, dpr };
  }

  function clearCanvas(canvas) {
    const { context, width, height, dpr } = fitCanvas(canvas);
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
  }

  function drawSignal(canvas, signal, progress = 1, color = null) {
    const { context, width, height, dpr } = fitCanvas(canvas);
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
    if (!Array.isArray(signal) || signal.length < 2) return;
    const finite = signal.filter(Number.isFinite);
    if (!finite.length) return;
    const maxAbs = Math.max(0.22, ...finite.map((value) => Math.abs(value))) * 1.12;
    const count = Math.max(2, Math.floor(signal.length * clamp(progress, 0, 1)));
    context.strokeStyle = color || (document.body.dataset.theme === "dark" ? "#66d2bd" : "#177f71");
    context.lineWidth = 1.7;
    context.lineJoin = "round";
    context.lineCap = "round";
    context.beginPath();
    for (let index = 0; index < count; index += 1) {
      const x = index / (signal.length - 1) * width;
      const y = height * 0.5 - (signal[index] / maxAbs) * height * 0.43;
      if (index) context.lineTo(x, y);
      else context.moveTo(x, y);
    }
    context.stroke();
  }

  function animateSignal(canvas, signal, duration = 900) {
    const token = runToken;
    const animationToken = ++signalAnimationToken;
    const started = performance.now();
    const tick = (now) => {
      if (token !== runToken || animationToken !== signalAnimationToken) return;
      const progress = Math.min(1, (now - started) / duration);
      drawSignal(canvas, signal, progress);
      if (progress < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function formatPercent(value, digits = 2) {
    const numeric = Number(value);
    return Number.isFinite(numeric) ? `${(numeric * 100).toFixed(digits)}%` : "—";
  }

  function formatDuration(seconds) {
    const value = Number(seconds);
    if (!Number.isFinite(value) || value < 0) return "—";
    if (value < 60) return `${Math.round(value)} 秒`;
    const minutes = Math.floor(value / 60);
    const remainder = Math.round(value % 60);
    if (minutes < 60) return `${minutes} 分 ${String(remainder).padStart(2, "0")} 秒`;
    const hours = Math.floor(minutes / 60);
    return `${hours} 小时 ${minutes % 60} 分`;
  }

  function formatInteger(value) {
    const numeric = Number(value);
    return Number.isFinite(numeric) ? Math.round(numeric).toLocaleString("zh-CN") : "—";
  }

  function officialThreshold() {
    const value = Number(latestStatus?.contract?.candidate?.decision_threshold);
    return Number.isFinite(value) ? value : OFFICIAL_THRESHOLD_FALLBACK;
  }

  function showWaveMessage(title, detail) {
    const overlay = $("waveOff");
    overlay.hidden = false;
    overlay.querySelector("b").textContent = title;
    overlay.querySelector("small").textContent = detail;
  }

  function showRecord(record, animate = false, animationDuration = 900) {
    currentIndex = Number(record.sampleIndex);
    $("recordTitle").textContent = `Test ${currentIndex + 1} · ${record.recordId}`;
    $("dataBadge").textContent = runMode === "fresh"
      ? "FRESH NATIVE · BS=1 · ONE-SHOT"
      : "WECG-L3 · BS=1 · ONE-SHOT";
    $("sampleCount").textContent = formatInteger(record.inputSamples || 2500);
    $("durationValue").textContent = `${Number(record.durationSeconds || 10).toFixed(1)} s · median centered`;
    if (Number.isFinite(Number(record.minMv)) && Number.isFinite(Number(record.maxMv))) {
      $("rangeValue").textContent = `range ${Number(record.minMv).toFixed(2)}–${Number(record.maxMv).toFixed(2)} mV`;
    } else {
      $("rangeValue").textContent = "range — mV";
    }
    if (Array.isArray(record.signal) && record.signal.length) {
      activeSignal = record.signal;
      $("waveOff").hidden = true;
      if (animate) animateSignal($("ecgCanvas"), record.signal, animationDuration);
      else drawSignal($("ecgCanvas"), record.signal);
    } else {
      activeSignal = idleSignal;
      clearCanvas($("ecgCanvas"));
      showWaveMessage("该记录没有浏览器波形预览", record.waveformReason || "模型输出仍来自真实 native 结果");
    }
  }

  function setPendingResult(copy = "LTsim MVM 处理中") {
    $("probability").textContent = "…";
    $("probRing").style.strokeDashoffset = "327";
    $("riskOrb").classList.remove("risk");
    $("riskLabel").textContent = copy;
    $("riskMeta").textContent = `固定阈值 ${officialThreshold().toFixed(3)}`;
  }

  function setResult(record) {
    const score = Number(record.observedScore);
    const prediction = Number(record.observedPrediction) === 1;
    if (!Number.isFinite(score)) {
      setPendingResult("该记录尚无 native 输出");
      return;
    }
    $("probability").textContent = `${(score * 100).toFixed(1)}%`;
    $("probRing").style.strokeDashoffset = String(327 * (1 - clamp(score, 0, 1)));
    $("riskOrb").classList.toggle("risk", prediction);
    $("riskLabel").textContent = prediction ? "AFIB 风险提示" : "未见 AFIB 风险提示";
    $("riskMeta").textContent = record.liveFingerprint
      ? `现场生成 · proof ${record.liveFingerprint} · bs=1 · one-shot`
      : `阈值 ${officialThreshold().toFixed(3)} · bs=1 · one-shot`;
  }

  const STATE_COPY = {
    running: ["FRESH NATIVE RUNNING", "running"],
    paused: ["PAUSED · RESUMABLE", "paused"],
    finalizing: ["FINALIZING SUMMARY", "running"],
    complete: ["NATIVE COMPLETE", "complete"],
    unavailable: ["SOURCE UNAVAILABLE", "error"],
  };

  function renderMetrics(status) {
    const observed = status.summary?.observed;
    const strict = status.summary?.strict;
    const resources = status.contract?.resources || {};
    const gazelle = Number(status.summary?.gazelleLatencyS || resources.gazelle_latency_s || 0.18102044);
    const isFinal = Boolean(status.metricsAreFinal);
    const sampleCount = Number(status.summary?.completed || status.metricsAsOf || 0);
    $("metricScope").textContent = observed
      ? `${isFinal ? "最终指标" : "阶段指标"} · ${formatInteger(sampleCount)} / ${formatInteger(status.expected)} 人`
      : "阶段指标 · 等待 summary";
    $("metricInterpretation").textContent = isFinal
      ? "单样本时间只采用 gazelle_latency(bs=1)；native simulator 执行不在此给出延迟数字"
      : "只有 summary.complete = true 时标为最终指标";
    const cards = observed ? [
      ["NATIVE ACCURACY", formatPercent(observed.accuracy, 6), `${formatInteger(observed.correct)} / ${formatInteger(observed.samples)} · one-shot`],
      ["STRICT UINT4", formatPercent(strict?.accuracy, 6), `${formatInteger(strict?.correct)} / ${formatInteger(strict?.samples)}`],
      ["SENSITIVITY", formatPercent(observed.sensitivity, 4), `TP ${formatInteger(observed.tp)} · FN ${formatInteger(observed.fn)}`],
      ["SPECIFICITY", formatPercent(observed.specificity, 4), `TN ${formatInteger(observed.tn)} · FP ${formatInteger(observed.fp)}`],
      ["MACRO F1", formatPercent(observed.macro_f1, 4), isFinal ? "final" : "interim"],
      ["STRICT / NATIVE AGREEMENT", formatPercent(status.summary?.compiledVsStrict?.prediction_agreement, 4), "same 1,537 patients"],
      ["NATIVE − STRICT", `${Number(status.summary?.nativeMinusStrictCorrect) >= 0 ? "+" : ""}${formatInteger(status.summary?.nativeMinusStrictCorrect)} 人`, "aggregate correct-count delta"],
      ["PARAMETERS", formatInteger(resources.trainable_parameters || 11769), "deployed model"],
      ["LTsim MVM", formatInteger(resources.learned_mvm_count || 5), `Conv/Linear optical ratio ${Number(resources.optical_linear_ratio ?? 1).toFixed(1)}`],
      ["GAZELLE LATENCY · BS=1", Number.isFinite(gazelle) ? `${gazelle.toFixed(8)} s` : "—", "licensed scoring interface"],
    ] : Array.from({ length: 10 }, () => ["WAITING FOR SUMMARY", "—", "no metric yet"]);
    $("officialMetrics").innerHTML = cards.map((card) => (
      `<article class="metric-card${observed ? "" : " placeholder"}"><span>${card[0]}</span><strong>${card[1]}</strong><small>${card[2]}</small></article>`
    )).join("");
    const interpretation = $("resultInterpretation");
    if (isFinal && observed && strict) {
      interpretation.hidden = false;
      interpretation.innerHTML = `<b>完整测试结果：</b> WECG-L3 的 one-shot native 为 ${formatInteger(observed.correct)} / ${formatInteger(observed.samples)}（${formatPercent(observed.accuracy, 6)}），strict uint4 为 ${formatInteger(strict.correct)} / ${formatInteger(strict.samples)}（${formatPercent(strict.accuracy, 6)}）。页面回放与现场推理使用同一 checkpoint、同一阈值和同一 5-MVM 部署图。`;
    } else {
      interpretation.hidden = true;
      interpretation.textContent = "";
    }
  }

  function renderEvidence(status = latestStatus) {
    const candidate = status?.contract?.candidate || {};
    const resources = status?.contract?.resources || {};
    const execution = status?.contract?.execution || {};
    const cards = [
      ["MODEL", status?.contract?.modelName || "WECG-L3", "same checkpoint for replay and live native"],
      ["TRAINABLE PARAMETERS", formatInteger(resources.trainable_parameters || 11769), "ordinary dense graph"],
      ["OPTICAL MACS", formatInteger(resources.trainable_optical_macs || 318768), "per 10 s record"],
      ["LTsim MVMs", formatInteger(resources.learned_mvm_count || 5), "3 Conv + 2 Linear"],
      ["OPTICAL LINEAR RATIO", formatPercent(resources.optical_linear_ratio ?? 1, 0), "matrix MAC accounting"],
      ["DEPLOYMENT", `bs=${formatInteger(execution.batch_size || 1)} · one-shot`, "training paths are not inference shots"],
      ["GAZELLE BS=1", `${Number(resources.gazelle_latency_s || 0.18102044).toFixed(8)} s`, "licensed scoring interface"],
      ["NATIVE EVIDENCE", "LTsim simulator", "not a physical-chip measurement"],
    ];
    $("evidenceGrid").innerHTML = cards.map((card) => (
      `<article class="evidence-card"><span>${card[0]}</span><strong>${card[1]}</strong><small>${card[2]}</small></article>`
    )).join("");
  }

  function renderArtifacts(status) {
    const files = status.files || {};
    const names = ["heartbeat", "summary", "progress", "contract"];
    $("artifactList").innerHTML = `<span>统一只读结果流：</span>${names.map((name) => {
      const file = files[name];
      return `<code title="${file?.path || name}">${file?.available === false ? "MISSING · " : ""}${file?.path?.split("/").pop() || name}</code>`;
    }).join("")}`;
  }

  function renderOfficialStatus(status) {
    const [label, stateClass] = STATE_COPY[status.state] || [String(status.state || "UNKNOWN").toUpperCase(), "error"];
    const completed = Number(status.completed || 0);
    const expected = Number(status.expected || OFFICIAL_EXPECTED);
    const progress = clamp(Number(status.progress ?? completed / expected), 0, 1);
    $("officialState").textContent = label;
    $("officialState").className = `official-state ${stateClass}`;
    $("systemStatus").textContent = label;
    $("topStatus").className = `status ${stateClass}`;
    $("sideStateDot").className = `state-dot ${stateClass}`;
    $("sideStateLabel").textContent = status.state === "running" ? "fresh native 正在写入" : status.state === "complete" ? "native 全量完成" : "native 可恢复但当前暂停";
    $("sourcePill").textContent = client.liveNativeAvailable
      ? "LIVE NATIVE READY"
      : status.transport || "READ-ONLY SOURCE";
    $("officialCompleted").textContent = formatInteger(completed);
    $("officialExpected").textContent = formatInteger(expected);
    $("officialProgressBar").style.width = `${(progress * 100).toFixed(3)}%`;
    $("officialPercent").textContent = `${(progress * 100).toFixed(2)}%`;
    $("progressCaption").textContent = status.metricsAreFinal
      ? `完整测试：one-shot native ${formatInteger(status.summary?.observed?.correct)} / ${formatInteger(expected)}`
      : `summary 指标截至 ${formatInteger(status.metricsAsOf)} 人`;

    if (status.state === "complete") {
      $("officialEta").textContent = "已完成";
      $("etaNote").textContent = "final summary available";
    } else if (status.state === "paused") {
      $("officialEta").textContent = "待恢复";
      $("etaNote").textContent = Number.isFinite(Number(status.etaSeconds))
        ? `上次估算 ${formatDuration(status.etaSeconds)}`
        : "heartbeat 已停止更新";
    } else {
      const adjustedEta = Number.isFinite(Number(status.etaSeconds))
        ? Math.max(0, Number(status.etaSeconds) - Number(status.heartbeatAgeS || 0))
        : NaN;
      $("officialEta").textContent = formatDuration(adjustedEta);
      $("etaNote").textContent = "heartbeat estimate · live";
    }
    $("officialLastRecord").textContent = status.lastRecord?.recordId || "—";
    $("lastRecordNote").textContent = Number.isFinite(Number(status.lastRecord?.sampleIndex))
      ? `sample ${Number(status.lastRecord.sampleIndex) + 1}`
      : "sample —";
    const gazelle = Number(status.summary?.gazelleLatencyS || status.contract?.resources?.gazelle_latency_s || 0.18102044);
    $("officialGazelle").textContent = Number.isFinite(gazelle) ? `${gazelle.toFixed(8)} s` : "—";
    if (status.updatedAt) {
      const updated = new Date(status.updatedAt);
      $("officialUpdated").textContent = updated.toLocaleTimeString("zh-CN", { hour12: false });
      $("updatedAge").textContent = Number.isFinite(Number(status.heartbeatAgeS)) ? `${Math.round(Number(status.heartbeatAgeS))} 秒前` : "mtime unavailable";
    } else {
      $("officialUpdated").textContent = "—";
      $("updatedAge").textContent = "mtime unavailable";
    }
    $("terminalState").textContent = status.state === "running" ? "LIVE FILES" : status.state.toUpperCase();
    $("assistantText").textContent = status.state === "running"
      ? `fresh 单条入口可用 · ${formatInteger(completed)} / ${formatInteger(expected)}`
      : status.state === "complete" ? "全量完成，可查最终指标" : "fresh 未写入，完整结果回放仍可用";
    renderMetrics(status);
    renderEvidence(status);
    renderArtifacts(status);
    updateModeCopy();
  }

  async function pollOfficialStatus({ quiet = false } = {}) {
    if (pollInFlight) return latestStatus;
    pollInFlight = true;
    try {
      const previousCompleted = Number(latestStatus?.completed || 0);
      const status = await client.status();
      latestStatus = status;
      renderOfficialStatus(status);
      if (!statusHasLogged) {
        log(`official source 已连接：${formatInteger(status.completed)} / ${formatInteger(status.expected)}；state=${status.state}。`, "DATA");
        statusHasLogged = true;
      } else if (!quiet && Number(status.completed) > previousCompleted) {
        log(`fresh native 进度更新：${formatInteger(status.completed)} / ${formatInteger(status.expected)}。`, "HEARTBEAT");
      }
      return status;
    } catch (error) {
      if (!quiet || !latestStatus) log(`状态读取失败：${error.message}`, "SOURCE");
      $("officialState").textContent = "SOURCE UNAVAILABLE";
      $("officialState").className = "official-state error";
      $("systemStatus").textContent = "SOURCE UNAVAILABLE";
      $("topStatus").className = "status error";
      $("terminalState").textContent = "OFFLINE";
      return latestStatus;
    } finally {
      pollInFlight = false;
    }
  }

  async function loadRecordRail(index) {
    const expected = Number(latestStatus?.expected || OFFICIAL_EXPECTED);
    const offset = clamp(index - 5, 0, Math.max(0, expected - 11));
    try {
      const page = await client.records(offset, Math.min(11, expected), "blind");
      $("recordRail").innerHTML = "";
      page.records.forEach((record) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = `record-chip${record.processed ? " processed" : ""}${record.sampleIndex === index ? " current" : ""}`;
        const title = document.createElement("b");
        const state = document.createElement("span");
        title.textContent = String(record.sampleIndex + 1);
        state.textContent = record.processed ? "native" : "pending";
        button.title = record.recordId;
        button.append(title, state);
        button.onclick = () => loadOfficialRecord(record.sampleIndex);
        $("recordRail").append(button);
      });
    } catch (error) {
      $("recordRail").textContent = `附近记录读取失败：${error.message}`;
    }
  }

  async function loadOfficialRecord(index) {
    const expected = Number(latestStatus?.expected || OFFICIAL_EXPECTED);
    browserIndex = clamp(Number(index) || 0, 0, expected - 1);
    const token = ++browserToken;
    $("testIndex").value = String(browserIndex + 1);
    $("testCanvasMessage").hidden = false;
    $("testCanvasMessage").textContent = "正在读取真实 Lead II…";
    try {
      const record = await client.record(browserIndex, "audit");
      if (token !== browserToken) return;
      $("testRecord").textContent = record.recordId;
      $("testState").textContent = record.processed ? "bs=1 · one-shot 已落盘" : "等待 one-shot native";
      $("testPrediction").textContent = record.processed
        ? Number(record.observedPrediction) === 1 ? "AFIB 风险提示" : "未见 AFIB 风险提示"
        : "—";
      $("testScore").textContent = record.processed && Number.isFinite(Number(record.observedScore))
        ? formatPercent(record.observedScore, 2)
        : "—";
      $("testTarget").textContent = record.processed && Number.isFinite(Number(record.target))
        ? Number(record.target) === 1 ? "AFIB" : "Non-AFIB"
        : "未提前读取";
      $("testAgreement").textContent = record.processed
        ? record.predictionAgreement ? "一致" : "不一致"
        : "—";
      if (Array.isArray(record.signal) && record.signal.length) {
        drawSignal($("testCanvas"), record.signal, 1, record.processed ? "#147d70" : "#7b918c");
        $("testCanvasMessage").hidden = true;
      } else {
        clearCanvas($("testCanvas"));
        $("testCanvasMessage").textContent = record.waveformReason || "Lead II 预览不可用";
      }
      loadRecordRail(browserIndex);
    } catch (error) {
      if (token !== browserToken) return;
      clearCanvas($("testCanvas"));
      $("testCanvasMessage").textContent = `记录读取失败：${error.message}`;
    }
  }

  function selectedBatchLabel(expected = OFFICIAL_EXPECTED) {
    if (batchCount !== "all") return `${batchCount} 人`;
    const processes = Number(client.liveFullStatus?.processParallelism || client.liveNativeStatus?.fullProcessParallelism || 1);
    const threads = Number(client.liveFullStatus?.threadsPerProcess || client.liveNativeStatus?.fullThreadsPerProcess || 1);
    return runMode === "fresh"
      ? `全量 ${formatInteger(expected)} 人 · ${processes}×${threads}`
      : `全量 ${formatInteger(expected)} 人`;
  }

  function resolvedBatchCount(expected, start = 0) {
    return batchCount === "all" ? Math.max(0, expected - start) : Number(batchCount);
  }

  function renderFullParallelStatus(status = client.liveFullStatus) {
    const panel = $("fullParallelPanel");
    if (!panel) return;
    if (status) client.liveFullStatus = status;
    const selected = runMode === "fresh" && batchCount === "all";
    const state = String(status?.state || "idle");
    const active = ["prewarming", "ready", "starting", "running", "stopping"].includes(state);
    panel.hidden = !(selected || active);
    const processes = Number(status?.processParallelism || client.liveNativeStatus?.fullProcessParallelism || 1);
    const threads = Number(status?.threadsPerProcess || 1);
    const workerCount = Number(status?.workerCount || processes);
    const readyWorkers = Number(status?.readyWorkers || 0);
    const poolReady = Boolean(status?.poolReady) && state === "ready";
    const completed = Number(status?.completed || 0);
    const expected = Number(status?.expected || latestStatus?.expected || OFFICIAL_EXPECTED);
    const inferenceProgress = clamp(Number(status?.progress ?? completed / Math.max(expected, 1)), 0, 1);
    const warmProgress = clamp(readyWorkers / Math.max(workerCount, 1), 0, 1);
    const progress = ["prewarming", "ready"].includes(state) ? warmProgress : inferenceProgress;
    const fullButton = document.querySelector('#batchButtons button[data-count="all"]');
    if (fullButton) fullButton.textContent = `全量 ${processes}×${threads}`;
    $("fullParallelShape").textContent = `${processes} workers × ${threads} thread${threads === 1 ? "" : "s"}`;
    $("fullParallelState").textContent = state === "prewarming"
      ? `PREWARM ${readyWorkers}/${workerCount}`
      : state === "ready"
        ? `READY ${readyWorkers}/${workerCount}`
        : state.toUpperCase();
    $("fullParallelCount").textContent = `${formatInteger(completed)} / ${formatInteger(expected)}`;
    $("fullParallelBar").style.width = `${(progress * 100).toFixed(3)}%`;
    const elapsed = Number(status?.elapsedWallS);
    $("fullParallelDetail").textContent = state === "prewarming"
      ? `${readyWorkers}/${workerCount} 个 LTsim worker 已完成模型与 MVM 缓存热身`
      : state === "ready"
        ? `全部 worker 已驻留；点击“开始全量”后同时释放`
        : active
          ? `逐人 bs=1、one-shot · 并行仅缩短周转${Number.isFinite(elapsed) ? ` · ${elapsed.toFixed(1)} s` : ""}`
          : state === "complete"
        ? `本轮现场结果已落盘 · proof ${String(status?.summary?.resultSha256 || "").slice(0, 16)}`
        : status?.message || "逐人 bs=1、one-shot；并行只缩短全量周转时间";

    const warmControl = $("fullWarmControl");
    warmControl.classList.toggle("prewarming", state === "prewarming" || fullPoolActionPending);
    warmControl.classList.toggle("ready", poolReady);
    warmControl.classList.toggle("error", state === "error");
    $("fullWarmState").textContent = state === "prewarming"
      ? `正在预热 · ${readyWorkers}/${workerCount}`
      : poolReady
        ? `READY · ${workerCount}/${workerCount}`
        : ["starting", "running", "stopping"].includes(state)
          ? `全量推理进行中 · ${processes}×${threads}`
          : state === "error"
            ? "预热或执行失败"
            : "尚未预热";
    $("fullWarmDetail").textContent = state === "prewarming"
      ? "各进程正在完成授权、模型加载、MVM 缓存和合成输入热身"
      : poolReady
        ? `${processes} 个进程 × ${threads} 线程均已驻留，测试记录尚未开始`
        : ["starting", "running", "stopping"].includes(state)
          ? "预热池已释放；每条记录仍独立执行 bs=1、one-shot"
          : status?.message || `将按 ${processes} 个进程 × ${threads} 线程建立全量池`;
    $("fullWarmButton").textContent = fullPoolActionPending
      ? "处理中…"
      : state === "prewarming"
        ? "停止预热"
        : poolReady
          ? "关闭全量池"
          : ["starting", "running", "stopping"].includes(state)
            ? "全量运行中"
            : "预热全量池";
    $("fullWarmButton").disabled = fullPoolActionPending || running || ["starting", "running", "stopping"].includes(state) || !client.liveNativeAvailable;
  }

  function renderWorkerStatus(worker = client.liveNativeStatus?.worker) {
    const control = $("workerControl");
    const ready = Boolean(worker?.ready);
    const state = worker?.state || (client.liveNativeEnabled ? "stopped" : "disabled");
    const fullState = String(client.liveFullStatus?.state || "idle");
    const fullActive = ["prewarming", "ready", "starting", "running", "stopping"].includes(fullState);
    const fullProcesses = Number(client.liveFullStatus?.processParallelism || client.liveNativeStatus?.fullProcessParallelism || 1);
    const fullThreads = Number(client.liveFullStatus?.threadsPerProcess || client.liveNativeStatus?.fullThreadsPerProcess || 1);
    control.classList.toggle("ready", ready);
    control.classList.toggle("starting", workerActionPending || state === "starting");
    if (!client.liveNativeEnabled) {
      $("workerState").textContent = "现场服务未启用";
      $("workerDetail").textContent = "终端先运行 ./scripts/start_ecg_live_native_demo.sh，再刷新页面";
      $("workerButton").textContent = "不可用";
      $("workerButton").disabled = true;
      return;
    }
    if (workerActionPending || state === "starting") {
      $("workerState").textContent = "正在预热";
      $("workerDetail").textContent = "容器授权、LTsim、模型与 MVM 缓存正在常驻";
      $("workerButton").textContent = "启动中…";
      $("workerButton").disabled = true;
      return;
    }
    if (state === "running" && ready) {
      $("workerState").textContent = "RUNNING · bs=1 one-shot";
      $("workerDetail").textContent = `${worker?.workerId || "warm worker"} · ${worker?.activeJobId || "native request"}`;
      $("workerButton").textContent = "推理中";
      $("workerButton").disabled = true;
      return;
    }
    if (ready) {
      const warmup = Number(worker?.warmupS);
      $("workerState").textContent = "READY · 模型已常驻";
      $("workerDetail").textContent = `${worker?.workerId || "warm worker"} · 已完成 ${formatInteger(worker?.jobsCompleted || 0)} 条${Number.isFinite(warmup) ? ` · 预热 ${warmup.toFixed(2)} s` : ""}`;
      $("workerButton").textContent = "关闭 LTsim";
      $("workerButton").disabled = running || fullActive;
    } else {
      const failedChecks = Object.entries(client.liveNativeStatus?.checks || {})
        .filter(([, passed]) => !passed)
        .map(([name]) => name);
      $("workerState").textContent = fullActive ? `FULL POOL · ${fullProcesses}×${fullThreads}` : state === "error" ? "启动失败" : "尚未启动";
      $("workerDetail").textContent = fullActive
        ? fullState === "ready"
          ? "常驻单条 worker 已释放；全量池已 READY，等待开始"
          : "常驻单条 worker 已释放；全量进程池独占计算资源"
        : worker?.message
          || (failedChecks.length
            ? `环境检查未通过：${failedChecks.join("、")}`
            : "点击后一次性完成冷启动，后续推理复用同一进程");
      $("workerButton").textContent = fullActive ? (fullState === "ready" ? "全量池 READY" : "全量池占用中") : "启动 LTsim";
      $("workerButton").disabled = fullActive || !client.liveNativeAvailable;
    }
    // In live mode the primary CTA also owns the cold-start action.  Keep it
    // clickable before READY so the operator does not have to discover a
    // second, smaller button inside the inference card.
    $("powerButton").disabled = runMode === "fresh" && !client.liveNativeAvailable;
  }

  async function toggleLiveWorker() {
    if (workerActionPending || running || !client.liveNativeEnabled) return;
    const stop = client.liveWorkerReady;
    workerActionPending = true;
    renderWorkerStatus({ state: "starting", ready: false });
    log(stop ? "正在关闭 LTsim 常驻进程。" : "正在启动 LTsim：容器、授权、模型和 MVM 缓存将一次性预热。", "RUNTIME");
    try {
      const result = await client.liveWorker(stop ? "stop" : "start");
      renderWorkerStatus(result.worker);
      if (result.worker?.ready) {
        const startup = Number(result.worker.startupWallS);
        log(`LTsim 已预热；worker=${result.worker.workerId}${Number.isFinite(startup) ? ` startup=${startup.toFixed(2)}s` : ""}。后续请求不再重开容器。`, "RUNTIME");
      } else {
        log("LTsim 常驻进程已关闭。", "RUNTIME");
      }
    } catch (error) {
      client.liveWorkerReady = false;
      renderWorkerStatus({ state: "error", ready: false, message: error.message });
      log(`LTsim 启动失败：${error.message}`, "RUNTIME");
    } finally {
      workerActionPending = false;
      renderWorkerStatus();
      updateModeCopy();
    }
  }

  async function toggleFullPrewarm() {
    if (fullPoolActionPending || running || !client.liveNativeEnabled) return;
    const state = String(client.liveFullStatus?.state || "idle");
    const stop = ["prewarming", "ready"].includes(state);
    fullPoolActionPending = true;
    renderFullParallelStatus();
    const processes = Number(client.liveFullStatus?.processParallelism || client.liveNativeStatus?.fullProcessParallelism || 1);
    const threads = Number(client.liveFullStatus?.threadsPerProcess || client.liveNativeStatus?.fullThreadsPerProcess || 1);
    log(
      stop
        ? `正在关闭 ${processes}×${threads} 全量 LTsim 预热池。`
        : `正在建立 ${processes} 个进程 × ${threads} 线程的全量 LTsim 预热池。`,
      "POOL",
    );
    try {
      const result = await client.liveFull(stop ? "stop" : "prewarm");
      renderWorkerStatus(result.worker || { state: "stopped", ready: false });
      renderFullParallelStatus(result.full);
      if (stop) {
        log("全量预热池已关闭。", "POOL");
      } else {
        log("全量 worker 已启动；界面会持续显示 READY 数量，尚不会读取测试记录。", "POOL");
      }
    } catch (error) {
      log(`全量池操作失败：${error.message}`, "POOL");
      renderFullParallelStatus({
        ...(client.liveFullStatus || {}),
        state: "error",
        message: error.message,
      });
    } finally {
      fullPoolActionPending = false;
      renderFullParallelStatus();
      renderWorkerStatus();
      updateModeCopy();
    }
  }

  function updateModeCopy() {
    const truth = $("modeTruth").querySelector(".truth-badge");
    const fullState = String(client.liveFullStatus?.state || "idle");
    const fullProcesses = Number(client.liveFullStatus?.processParallelism || client.liveNativeStatus?.fullProcessParallelism || 1);
    const fullThreads = Number(client.liveFullStatus?.threadsPerProcess || client.liveNativeStatus?.fullThreadsPerProcess || 1);
    const fullWorkers = Number(client.liveFullStatus?.workerCount || fullProcesses);
    const fullReadyWorkers = Number(client.liveFullStatus?.readyWorkers || 0);
    const fullPoolReady = fullState === "ready" && Boolean(client.liveFullStatus?.poolReady);
    const fullPoolResident = ["prewarming", "ready", "starting", "running", "stopping"].includes(fullState);
    document.querySelectorAll("#batchButtons button").forEach((button) => {
      button.disabled = running
        || (runMode === "fresh" && !client.liveNativeAvailable)
        || (fullPoolResident && button.dataset.count !== "all");
    });
    if (runMode === "fresh") {
      truth.className = "truth-badge fresh";
      truth.textContent = batchCount === "all"
        ? fullPoolReady
          ? `LIVE LTSIM · FULL READY ${fullProcesses}×${fullThreads} · BS=1`
          : fullState === "prewarming"
            ? `LIVE LTSIM · PREWARM ${fullReadyWorkers}/${fullWorkers}`
            : `LIVE LTSIM · FULL ${fullProcesses}×${fullThreads} · BS=1`
        : client.liveWorkerReady
          ? "LIVE LTSIM · WARM · BS=1"
          : client.liveNativeAvailable
            ? "LIVE LTSIM · WAITING FOR START"
        : "FRESH FOLLOW · BS=1 · ONE-SHOT";
      $("modeDescription").textContent = batchCount === "all" && client.liveNativeAvailable
        ? `全量模式按 ${fullProcesses} 个进程 × ${fullThreads} 线程建立 LTsim 池；READY 前不读取测试记录。释放后每位患者仍独立执行 bs=1、one-shot，并行只缩短全量周转。`
        : client.liveWorkerReady
          ? "LTsim 已常驻。1 / 2 / 5 / 10 / 20 均由同一 worker 按顺序执行，每位患者生成独立的 bs=1、one-shot 现场凭据。"
          : client.liveNativeAvailable
            ? "小批量使用单个常驻 worker；全量模式先建立与配置核数一致的 LTsim 进程池。"
          : latestStatus?.state === "running"
            ? "监听独立执行在启动边界之后新增的一条 fsynced one-shot native 记录。"
            : "现场 native 服务未启用；当前可使用完整结果回放。";
      $("powerEyebrow").textContent = "FRESH NATIVE · BS=1";
      $("powerLabel").textContent = batchCount === "all" && client.liveNativeAvailable
        ? fullPoolReady
          ? `开始 ${selectedBatchLabel(latestStatus?.expected || OFFICIAL_EXPECTED)}`
          : fullState === "prewarming"
            ? `等待 READY · ${fullReadyWorkers} / ${fullWorkers}`
            : "先预热全量池"
        : client.liveWorkerReady
          ? `现场推理 ${selectedBatchLabel(latestStatus?.expected || OFFICIAL_EXPECTED)}`
          : client.liveNativeAvailable
            ? "启动并预热 LTsim"
          : "监听 1 条 one-shot native";
      if ($("batchCaption")) {
        $("batchCaption").textContent = client.liveNativeAvailable
          ? batchCount === "all"
            ? `全量采用 ${fullProcesses} workers × ${fullThreads} thread${fullThreads === 1 ? "" : "s"}；单条至 20 条走常驻 worker`
            : "现场 native 数量（常驻 worker 逐人 bs=1）"
          : "完整结果回放人数 · fresh follow 固定单条";
      }
    } else {
      truth.className = "truth-badge replay";
      truth.textContent = "WECG-L3 · COMPLETE TEST REPLAY";
      $("modeDescription").textContent = "完整 1,537 人统一结果流：每行都来自 bs=1、one-shot native 落盘结果；动画只是回放，不重新推理。";
      $("powerEyebrow").textContent = "WECG-L3 · ONE-SHOT REPLAY";
      $("powerLabel").textContent = `开始 ${selectedBatchLabel(latestStatus?.expected || OFFICIAL_EXPECTED)}回放`;
      if ($("batchCaption")) $("batchCaption").textContent = "完整结果回放人数";
    }
    renderWorkerStatus();
    renderFullParallelStatus();
    if (running) {
      const completed = Number(client.liveFullStatus?.completed || 0);
      const expected = Number(client.liveFullStatus?.expected || latestStatus?.expected || OFFICIAL_EXPECTED);
      $("powerLabel").textContent = runMode === "fresh" && batchCount === "all"
        ? `停止全量 · ${completed} / ${expected}`
        : "停止本轮";
      $("powerButton").disabled = false;
    } else {
      $("powerButton").disabled = runMode === "fresh" && (
        !client.liveNativeAvailable
        || fullPoolActionPending
        || (batchCount === "all" && ["prewarming", "starting", "running", "stopping"].includes(fullState))
      );
    }
  }

  function selectMode(mode) {
    if (running || !["replay", "fresh"].includes(mode)) return;
    runMode = mode;
    if (mode === "fresh") {
      batchCount = 1;
      document.querySelectorAll("#batchButtons button").forEach((button) => {
        button.classList.toggle("selected", Number(button.dataset.count) === 1);
      });
    }
    document.body.dataset.runMode = mode;
    document.querySelectorAll(".mode-tab").forEach((button) => {
      button.classList.toggle("selected", button.dataset.mode === mode);
    });
    updateModeCopy();
    log(mode === "fresh"
      ? "已切换现场 native：预热后可从单条运行到全量，每位患者仍为 bs=1、one-shot。"
      : "已切换 WECG-L3 完整结果回放：读取既有 one-shot native 行，不触发新执行。", "MODE");
  }

  function setRunningState(value) {
    running = value;
    const fullProcesses = Number(client.liveFullStatus?.processParallelism || client.liveNativeStatus?.fullProcessParallelism || 1);
    const fullThreads = Number(client.liveFullStatus?.threadsPerProcess || client.liveNativeStatus?.fullThreadsPerProcess || 1);
    document.body.dataset.power = value ? "on" : "off";
    document.querySelectorAll(".mode-tab").forEach((button) => { button.disabled = value; });
    document.querySelectorAll("#batchButtons button").forEach((button) => {
      button.disabled = value || (runMode === "fresh" && !client.liveNativeAvailable);
    });
    $("workerButton").disabled = value || workerActionPending;
    $("fullWarmButton").disabled = value || fullPoolActionPending;
    $("neuralFlow").classList.toggle("active", value);
    document.querySelector(".wave-stage").classList.toggle("running", value);
    if (value) {
      $("powerLabel").textContent = "停止本轮";
      $("runState").textContent = runMode === "fresh"
        ? batchCount === "all" ? `FULL NATIVE ${fullProcesses}×${fullThreads}` : "NATIVE RUNNING"
        : "REPLAYING";
      $("assistantText").textContent = runMode === "fresh"
        ? client.liveNativeAvailable
          ? batchCount === "all"
            ? `${fullProcesses} 个 LTsim worker × ${fullThreads} 线程正在并行遍历`
            : "常驻 LTsim 正在逐人执行 one-shot"
          : "等待一条新增 one-shot 行"
        : "正在回放完整 one-shot 记录";
    } else {
      updateModeCopy();
    }
  }

  async function presentRecord(record, source, batch) {
    if (!record.processed) throw new Error(`test ${record.sampleIndex + 1} 尚无 native 输出`);
    showRecord(record, true);
    setPendingResult(source === "fresh" ? "fresh native 结果已到达" : "完整 native 结果回放中");
    log(
      `test=${record.sampleIndex + 1}/${latestStatus?.expected || OFFICIAL_EXPECTED} record=${record.recordId} bs=1 one-shot → rhythm grid → Conv1..3 → mean/max → FC`,
      source === "fresh" ? "FRESH" : "REPLAY",
    );
    const fastTraversal = batchCount === "all" || Number(batchCount) > 20;
    await sleep(fastTraversal ? 15 : source === "fresh" ? 420 : 820);
    setResult(record);
    const item = { time: new Date(), record, source };
    batch.push(item);
    history.unshift(item);
    if (history.length > 100) history.length = 100;
    log(
      `record=${record.recordId} 输出=${Number(record.observedPrediction) === 1 ? "AFIB risk" : "no AFIB risk"} score=${Number(record.observedScore).toFixed(4)} execution=bs1_one_shot`,
      "RESULT",
    );
    await sleep(fastTraversal ? 5 : 150);
  }

  async function runFrozenReplay(token) {
    const status = await pollOfficialStatus({ quiet: true });
    const available = Number(status?.completed || 0);
    if (!available) throw new Error("尚无可回放的 native 记录");
    const batchStart=currentIndex;
    let cursor = Number.isInteger(replayCursor) ? replayCursor : batchStart;
    if (cursor >= available) cursor = 0;
    const batch = [];
    const count = resolvedBatchCount(available, 0);
    for (let offset = 0; offset < count; offset += 1) {
      if (token !== runToken) return;
      const index = (cursor + offset) % available;
      const record = await client.record(index, "blind");
      if (token !== runToken) return;
      await presentRecord(record, "replay", batch);
    }
    replayCursor = (cursor + count) % available;
    renderHistory(batch);
    log(`完整结果回放完成：${batch.length} 人；未启动新的 native 执行。`, "REPLAY");
  }

  async function runFreshFollow(token) {
    let status = await pollOfficialStatus({ quiet: true });
    if (!status || status.state !== "running") {
      throw new Error("fresh native 当前没有新增写入；本次单条入口未用冻结回放替代");
    }
    const known = new Set(status.processedIndices || []);
    const batch = [];
    log(`fresh 边界已冻结在 ${known.size} 条；等待一条新增的 bs=1 one-shot 结果。`, "FRESH");
    while (!batch.length && token === runToken) {
      status = await client.status();
      latestStatus = status;
      renderOfficialStatus(status);
      const nextIndex = (status.processedIndices || []).find((index) => !known.has(index));
      if (Number.isInteger(nextIndex)) {
        const record = await client.record(nextIndex, "blind");
        if (token !== runToken) return;
        await presentRecord(record, "fresh", batch);
      }
      if (batch.length) break;
      if (!["running", "finalizing"].includes(status.state)) {
        throw new Error(`fresh native 在新行到达前进入 ${status.state}；未用冻结结果补位`);
      }
      await sleep(700);
    }
    renderHistory(batch);
    if (batch.length !== 1) {
      throw new Error("fresh native 结束，未收到单条新增 one-shot 结果");
    }
    log("fresh native 单条完成：bs=1、one-shot，产生于启动边界之后。", "FRESH");
  }

  function blindPreview(record) {
    const preview = { ...record, processed: false };
    [
      "observedPrediction", "observedScore", "observedMargin",
      "strictPrediction", "strictScore", "strictMargin",
      "predictionAgreement", "target", "observedCorrect", "strictCorrect",
    ].forEach((key) => { delete preview[key]; });
    return preview;
  }

  async function renderFullLiveRecord(status, token, force = false) {
    const latest = status?.latestRecord
      || (Array.isArray(status?.recentRecords) ? status.recentRecords.at(-1) : null);
    if (!latest || !Number.isInteger(Number(latest.sampleIndex))) return null;
    const key = [
      status.runId,
      latest.recordId,
      latest.finishedAtNs || latest.observedScore,
    ].join(":");
    if (!force && key === fullRenderedRecordKey) return null;
    const preview = blindPreview(await client.record(Number(latest.sampleIndex), "blind"));
    if (token !== runToken) return null;
    showRecord(preview, true, 420);
    setPendingResult(`Worker ${Number(latest.worker ?? 0) + 1} 的 native 结果返回中`);
    $("assistantText").textContent = `Test ${Number(latest.sampleIndex) + 1} · ${latest.recordId} · bs=1 one-shot`;
    log(
      `worker=${Number(latest.worker ?? 0) + 1} test=${Number(latest.sampleIndex) + 1} record=${latest.recordId} 完成；切换到本条真实 Lead II。`,
      "STREAM",
    );
    await sleep(110);
    if (token !== runToken) return null;
    const record = {
      ...preview,
      processed: true,
      backend: "ltsim",
      batchSize: 1,
      nativeShots: 1,
      strictPrediction: Number(latest.strictPrediction),
      strictScore: Number(latest.strictScore),
      strictMargin: scoreToLogit(latest.strictScore),
      observedPrediction: Number(latest.observedPrediction),
      observedScore: Number(latest.observedScore),
      observedMargin: scoreToLogit(latest.observedScore),
      predictionAgreement: Boolean(latest.predictionAgreement),
      elapsedS: Number(latest.elapsedS),
      liveSessionId: status.runId,
      liveFingerprint: String(status?.summary?.resultSha256 || status.runId || "").slice(0, 16),
    };
    setResult(record);
    const item = { time: new Date(), record, source: "fresh" };
    history.unshift(item);
    if (history.length > 100) history.length = 100;
    renderHistory([item]);
    currentIndex = Number(latest.sampleIndex);
    liveCursor = currentIndex;
    fullRenderedRecordKey = key;
    log(
      `record=${record.recordId} 输出=${Number(record.observedPrediction) === 1 ? "AFIB risk" : "no AFIB risk"} score=${Number(record.observedScore).toFixed(4)} execution=bs1_one_shot`,
      "RESULT",
    );
    return record;
  }

  async function runLiveFullParallel(token) {
    fullRenderedRecordKey = "";
    if (!(client.liveFullStatus?.state === "ready" && client.liveFullStatus?.poolReady)) {
      throw new Error("全量 LTsim 池尚未 READY，请先完成全量预热");
    }
    const started = await client.liveFull("start");
    let status = started.full;
    renderWorkerStatus(started.worker || { state: "stopped", ready: false });
    renderFullParallelStatus(status);
    const processes = Number(status?.processParallelism || 1);
    const threads = Number(status?.threadsPerProcess || 1);
    log(
      `全量 fresh native 已启动：${processes} 个独立进程 × ${threads} 线程；每条记录仍为 bs=1、one-shot。`,
      "FULL",
    );
    log(
      "并行度只用于全量周转；单样本评分延迟继续采用 gazelle_latency(bs=1)=0.18102044 s。",
      "CONTRACT",
    );
    let loggedBucket = -1;
    while (token === runToken) {
      status = await client.liveFullStatusPoll();
      renderFullParallelStatus(status);
      await renderFullLiveRecord(status, token);
      const completed = Number(status?.completed || 0);
      const expected = Number(status?.expected || OFFICIAL_EXPECTED);
      $("runState").textContent = `FULL ${completed} / ${expected}`;
      $("powerLabel").textContent = `停止全量 · ${completed} / ${expected}`;
      if (!status?.latestRecord) {
        $("assistantText").textContent = `${processes}×${threads} 周转并行 · 单条仍 bs=1 one-shot`;
      }
      const bucket = Math.floor(completed / 64);
      if (bucket !== loggedBucket || completed === expected) {
        loggedBucket = bucket;
        const active = (status?.workers || []).filter((worker) => worker.state === "running").length;
        log(`进度 ${completed}/${expected} · active_workers=${active}/${processes}`, "HEARTBEAT");
      }
      if (["complete", "error", "cancelled"].includes(status?.state)) break;
      await sleep(500);
    }
    if (token !== runToken) return;
    if (status?.state !== "complete") {
      throw new Error(status?.message || `全量 native 进入 ${status?.state || "unknown"}`);
    }
    const summary = status.summary || {};
    await renderFullLiveRecord(status, token);
    const native = summary.observed || {};
    log(
      `全量 fresh native 完成：${formatInteger(status.completed)} 人；结果已独立落盘，proof=${String(summary.resultSha256 || "").slice(0, 16)}。`,
      "FULL",
    );
    if (Number.isFinite(Number(native.accuracy))) {
      log(`本轮汇总 accuracy=${formatPercent(native.accuracy, 4)}；${processes}×${threads} 仅表示全量周转并行。`, "SUMMARY");
    }
    await client.liveStatus().catch(() => null);
    renderWorkerStatus();
  }

  async function runLiveNative(token) {
    if (batchCount === "all") {
      await runLiveFullParallel(token);
      return;
    }
    if (!client.liveWorkerReady) {
      throw new Error("请先点击“启动 LTsim”，等待模型与 MVM 缓存进入 READY 状态");
    }
    const status = await pollOfficialStatus({ quiet: true });
    const expected = Number(status?.expected || OFFICIAL_EXPECTED);
    const requested = Number($("liveIndex")?.value || liveCursor + 1);
    const start = clamp(Math.round(requested) - 1, 0, expected - 1);
    const count = Math.min(resolvedBatchCount(expected, start), expected - start);
    const batch = [];
    log(
      `现场 native 已启动：worker=${client.liveNativeStatus?.worker?.workerId || "warm"}，从 test ${start + 1} 开始，逐人 bs=1、one-shot，共 ${count} 人。`,
      "LIVE",
    );
    for (let offset = 0; offset < count; offset += 1) {
      if (token !== runToken) return;
      const index = start + offset;
      $("runState").textContent = `NATIVE ${offset + 1} / ${count}`;
      $("powerLabel").textContent = `推理 ${offset + 1} / ${count}`;
      $("assistantText").textContent = `Test ${index + 1} · bs=1 one-shot`;
      const preview = blindPreview(await client.record(index, "blind"));
      showRecord(preview, true);
      setPendingResult("真实 LTsim native 推理中");
      log(
        `test=${index + 1}/${expected} record=${preview.recordId} 波形已载入；标签未提供给现场推理接口。`,
        "INPUT",
      );
      const response = await client.liveInfer(index);
      if (token !== runToken) return;
      const record = response.record;
      await presentRecord(record, "fresh", batch);
      log(
        `session=${response.session?.id || record.liveSessionId} proof=${String(response.session?.resultFingerprint || record.liveFingerprint || "").slice(0, 16)} 新生成并落盘；warm worker 未重开容器。`,
        "LIVE",
      );
    }
    liveCursor = Math.min(expected - 1, start + count);
    if ($("liveIndex")) $("liveIndex").value = String(liveCursor + 1);
    renderHistory(batch);
    log(`现场 native 完成：${batch.length} 人，全部为独立 bs=1 one-shot。`, "LIVE");
    await client.liveStatus().catch(() => null);
    renderWorkerStatus();
  }

  async function startRun() {
    if (running) {
      runToken += 1;
      if (runMode === "fresh" && batchCount === "all" && client.liveNativeEnabled) {
        const processes = Number(client.liveFullStatus?.processParallelism || 1);
        const threads = Number(client.liveFullStatus?.threadsPerProcess || 1);
        $("powerLabel").textContent = `正在停止 ${processes}×${threads}…`;
        try {
          const stopped = await client.liveFull("stop");
          renderFullParallelStatus(stopped.full);
          log(`全量 ${processes}×${threads} 进程池已停止；已完成的分片日志仍保留。`, "FULL");
        } catch (error) {
          log(`停止全量进程池失败：${error.message}`, "FULL");
        }
      }
      setRunningState(false);
      $("runState").textContent = "CANCELLED";
      log("本轮由用户停止。", "LOCAL");
      return;
    }
    if (
      runMode === "fresh"
      && batchCount === "all"
      && client.liveNativeAvailable
      && !(client.liveFullStatus?.state === "ready" && client.liveFullStatus?.poolReady)
    ) {
      if (client.liveFullStatus?.state !== "prewarming") await toggleFullPrewarm();
      return;
    }
    if (
      runMode === "fresh"
      && batchCount !== "all"
      && client.liveNativeAvailable
      && !client.liveWorkerReady
    ) {
      await toggleLiveWorker();
      return;
    }
    const token = ++runToken;
    setRunningState(true);
    try {
      if (runMode === "fresh") {
        if (client.liveNativeAvailable) await runLiveNative(token);
        else await runFreshFollow(token);
      }
      else await runFrozenReplay(token);
      if (token === runToken) {
        $("runState").textContent = "COMPLETE";
        $("assistantText").textContent = "本轮完成，可继续遍历";
      }
    } catch (error) {
      if (token === runToken) {
        $("runState").textContent = "NOT RUN";
        $("assistantText").textContent = "来源边界已保留";
        log(error.message, runMode === "fresh" ? "FRESH" : "REPLAY");
      }
    } finally {
      if (token === runToken) setRunningState(false);
    }
  }

  function renderHistory(batch = []) {
    const body = $("historyBody");
    body.innerHTML = "";
    if (!history.length) {
      body.innerHTML = '<tr class="empty-row"><td colspan="7">启动一次现场演示后显示结果</td></tr>';
      $("batchSummary").className = "summary empty";
      $("batchSummary").innerHTML = "<span>尚无完整批次</span>";
      return;
    }
    history.forEach(({ time, record, source }) => {
      const row = document.createElement("tr");
      const values = [
        time.toLocaleTimeString("zh-CN", { hour12: false }),
        String(Number(record.sampleIndex) + 1),
        record.recordId,
        Number(record.observedPrediction) === 1 ? "AFIB 风险提示" : "未见 AFIB 风险提示",
        formatPercent(record.observedScore, 2),
        "bs=1 · one-shot",
      ];
      values.forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      });
      const sourceCell = document.createElement("td");
      const sourceTag = document.createElement("span");
      sourceTag.className = `source-tag ${source}`;
      sourceTag.textContent = source === "fresh" ? "fresh native" : "完整结果";
      sourceCell.append(sourceTag);
      row.append(sourceCell);
      body.append(row);
    });
    if (batch.length) {
      const risks = batch.filter(({ record }) => Number(record.observedPrediction) === 1).length;
      const fresh = batch.filter(({ source }) => source === "fresh").length;
      $("batchSummary").className = "summary";
      $("batchSummary").innerHTML = `<span>本轮 <b>${batch.length}</b> 人</span><span>AFIB 风险提示 <b>${risks}</b></span><span>未见风险提示 <b>${batch.length - risks}</b></span><span>fresh / replay <b>${fresh} / ${batch.length - fresh}</b></span>`;
    }
  }

  const STAGES = [
    { title: "Lead II", detail: "真实 10 秒单导联输入 · 2,500 samples", context: 1, kind: "signal" },
    { title: "节律整理", detail: "设备侧 R-peak / RR 整理 · 形成 5×128 事件序列", context: 1, kind: "rail" },
    { title: "Conv1", detail: "5→20 · k7/s2 · [1,64,71,20]", context: 7 / 128, kind: "network", input: 5, output: 20 },
    { title: "Conv2", detail: "20→32 · k5/s2 · [1,32,101,32]", context: 15 / 128, kind: "network", input: 20, output: 32 },
    { title: "Conv3", detail: "32→40 · k3 · [1,32,97,40]", context: 23 / 128, kind: "network", input: 32, output: 40 },
    { title: "统计归约", detail: "固定 mean + max · 40×32 → 80-D", context: 1, kind: "pool" },
    { title: "Optical FC", detail: "80→48 · [1,1,81,48]", context: 1, kind: "head", input: 80, output: 48 },
    { title: "Optical output", detail: "48→1 · [1,1,49,1] · 阈值 0.385", context: 1, kind: "head", input: 48, output: 1 },
  ];
  let pipelineStage = 0;
  let pipelineTimer = null;

  function sampledNodeCount(channels) {
    return clamp(Math.ceil(Math.sqrt(Number(channels) || 2)) + 2, 3, 8);
  }

  function networkColumn(label, count, options = {}) {
    const column = document.createElement("div");
    column.className = "network-column";
    for (let index = 0; index < count; index += 1) {
      const node = document.createElement("i");
      node.className = "network-node";
      if (options.active) node.classList.add("active");
      if (options.removed?.includes(index)) node.classList.add("removed");
      column.append(node);
    }
    const caption = document.createElement("small");
    caption.textContent = label;
    column.append(caption);
    return column;
  }

  function renderNetwork(stage) {
    const graph = document.createElement("div");
    graph.className = "network-graph";
    const inputCount = sampledNodeCount(stage.input);
    const outputCount = sampledNodeCount(stage.output);
    const links = document.createElement("div");
    links.className = "network-links";
    links.append(document.createElement("i"));
    const removed = stage.kind === "prune" ? [Math.max(1, inputCount - 3), inputCount - 1] : [];
    graph.append(
      networkColumn(`input · ${stage.input}`, inputCount, { removed }),
      links,
      networkColumn(`dense MVM`, Math.max(3, Math.min(6, outputCount - 1)), { active: true }),
      networkColumn(`output · ${stage.output}`, outputCount),
    );
    if (stage.kind === "prune") {
      const callout = document.createElement("span");
      callout.className = "prune-callout";
      callout.textContent = "16 → 14 · no mask";
      graph.append(callout);
    }
    return graph;
  }

  function renderStageVisualization(stage) {
    const visualization = $("stageViz");
    visualization.innerHTML = "";
    if (["network", "prune"].includes(stage.kind)) {
      visualization.append(renderNetwork(stage));
      return;
    }
    if (["signal", "rail"].includes(stage.kind)) {
      const rails = document.createElement("div");
      rails.className = "rail-viz";
      const count = stage.kind === "rail" ? 2 : 1;
      for (let index = 0; index < count; index += 1) {
        const rail = document.createElement("div");
        rail.className = "rail-line";
        const label = document.createElement("small");
        label.textContent = count === 1 ? stage.title : index === 0 ? "positive rail" : "negative rail";
        rail.append(label);
        rails.append(rail);
      }
      visualization.append(rails);
      return;
    }
    if (stage.kind === "pool") {
      const pool = document.createElement("div");
      pool.className = "pool-viz";
      [52, 84, 64, 98, 73, 90].forEach((height, index) => {
        const bar = document.createElement("i");
        bar.className = "pool-bar";
        bar.style.height = `${height}px`;
        bar.style.animationDelay = `${index * 90}ms`;
        pool.append(bar);
      });
      visualization.append(pool);
      return;
    }
    const head = document.createElement("div");
    head.className = "head-viz";
    head.innerHTML = `<span class="head-disc">${stage.input}-D</span><span class="head-arrow">→</span><span class="head-disc">${stage.output} output${stage.output === 1 ? "" : "s"}</span>`;
    visualization.append(head);
  }

  function renderStage() {
    const stage = STAGES[pipelineStage];
    const contextPercent = clamp(stage.context * 100, 4, 100);
    $("stageTitle").textContent = stage.title;
    $("stageDetail").textContent = stage.detail;
    $("stageProgress").style.width = `${(pipelineStage + 1) / STAGES.length * 100}%`;
    $("rfWindow").style.left = `${(100 - contextPercent) / 2}%`;
    $("rfWindow").style.width = `${contextPercent}%`;
    $("rfWindow").classList.toggle("full", contextPercent >= 99);
    document.querySelectorAll(".pipeline-stage").forEach((element, index) => {
      element.classList.toggle("active", index === pipelineStage);
    });
    renderStageVisualization(stage);
    drawSignal($("rfCanvas"), activeSignal || idleSignal);
  }

  function playPipeline() {
    clearInterval(pipelineTimer);
    pipelineStage = 0;
    renderStage();
    $("pipelinePlay").textContent = "播放中…";
    pipelineTimer = setInterval(() => {
      pipelineStage += 1;
      if (pipelineStage >= STAGES.length) {
        clearInterval(pipelineTimer);
        pipelineStage = STAGES.length - 1;
        $("pipelinePlay").textContent = "↻ 再次重放";
        return;
      }
      renderStage();
    }, 1050);
  }

  function initializePipeline() {
    $("pipelineStages").innerHTML = "";
    STAGES.forEach((stage, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "pipeline-stage";
      button.textContent = stage.title;
      button.onclick = () => {
        clearInterval(pipelineTimer);
        pipelineStage = index;
        $("pipelinePlay").textContent = "▶ 重放网络";
        renderStage();
      };
      $("pipelineStages").append(button);
    });
    $("shapeStrip").innerHTML = '<span>official dense MVM shapes</span>' + OFFICIAL_SHAPES.map((shape) => `<code>[${shape.join(",")}]</code>`).join("");
    renderStage();
  }

  document.querySelectorAll(".nav").forEach((navigation) => {
    navigation.onclick = () => {
      document.querySelectorAll(".nav").forEach((item) => item.classList.remove("active"));
      navigation.classList.add("active");
      $(navigation.dataset.target).scrollIntoView({ behavior: "smooth" });
    };
  });
  document.querySelectorAll(".mode-tab").forEach((button) => {
    button.onclick = () => selectMode(button.dataset.mode);
  });
  document.querySelectorAll("#batchButtons button").forEach((button) => {
    button.onclick = () => {
      if (running) return;
      const raw = button.dataset.count;
      if (runMode === "fresh" && !client.liveNativeAvailable) return;
      batchCount = raw === "all" ? "all" : Number(raw);
      if (batchCount === "all" && $("liveIndex")) $("liveIndex").value = "1";
      document.querySelectorAll("#batchButtons button").forEach((item) => item.classList.toggle("selected", item === button));
      updateModeCopy();
      renderFullParallelStatus();
    };
  });

  $("powerButton").onclick = startRun;
  $("workerButton").onclick = toggleLiveWorker;
  $("fullWarmButton").onclick = toggleFullPrewarm;
  $("clearHistory").onclick = () => { history = []; renderHistory(); };
  $("testPrev").onclick = () => loadOfficialRecord(browserIndex - 1);
  $("testNext").onclick = () => loadOfficialRecord(browserIndex + 1);
  $("testIndex").onchange = (event) => loadOfficialRecord(Number(event.target.value) - 1);
  $("pipelinePlay").onclick = playPipeline;
  $("themeToggle").onclick = () => {
    document.body.dataset.theme = document.body.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("rhythmtail-theme", document.body.dataset.theme); } catch (_error) { /* no-op */ }
    if ($("waveOff").hidden) drawSignal($("ecgCanvas"), activeSignal);
    renderStage();
    loadOfficialRecord(browserIndex);
  };
  $("fullscreenBtn").onclick = () => (
    document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.()
  );
  window.addEventListener("resize", () => {
    if ($("waveOff").hidden) drawSignal($("ecgCanvas"), activeSignal);
    renderStage();
    if ($("testCanvasMessage").hidden) loadOfficialRecord(browserIndex);
  });

  try {
    document.body.dataset.theme = localStorage.getItem("rhythmtail-theme") === "dark" ? "dark" : "light";
  } catch (_error) {
    document.body.dataset.theme = "light";
  }
  initializePipeline();
  renderEvidence();
  renderMetrics({ summary: null, expected: OFFICIAL_EXPECTED });
  updateModeCopy();
  client.health().then((health) => {
    if (health.liveNativeEnabled && health.liveNative?.available) {
      if ($("terminalSource")) $("terminalSource").textContent = "browser://wecg-l3/live-native-ltsim";
      // A live-capable launch is intended for the on-site path.  Enter that
      // mode automatically; read-only launches continue to default to replay.
      if (!running && runMode !== "fresh") selectMode("fresh");
      renderWorkerStatus(health.liveNative.worker);
      renderFullParallelStatus(health.liveNative.full);
      const poolState = String(health.liveNative?.full?.state || "idle");
      const poolReady = Number(health.liveNative?.full?.readyWorkers || 0);
      const poolWorkers = Number(health.liveNative?.full?.workerCount || health.liveNative?.fullProcessParallelism || 1);
      log(poolState === "ready"
        ? `全量 LTsim 池已经 READY ${poolReady}/${poolWorkers}，可直接释放开始全量推理。`
        : health.liveNative.workerReady
          ? "LTsim 常驻进程已经 READY，可直接执行新的 bs=1 one-shot 推理。"
          : "现场服务已就绪；小批量与全量分别提供独立预热入口。", "LIVE");
    } else if (health.liveNativeEnabled) {
      const failed = Object.entries(health.liveNative?.checks || {})
        .filter(([_name, ok]) => !ok)
        .map(([name]) => name)
        .join(", ");
      log(`现场 native 已配置但预检未通过：${failed || "unknown"}。`, "LIVE");
    }
    updateModeCopy();
  }).catch((error) => {
    client.liveNativeEnabled = false;
    client.liveNativeAvailable = false;
    client.liveWorkerReady = false;
    log(`现场 native 健康检查不可用：${error.message}。`, "LIVE");
    updateModeCopy();
  });
  async function pollLiveWorkerStatus() {
    if (!client.liveNativeEnabled || workerActionPending || fullPoolActionPending) return;
    try {
      const status = await client.liveStatus();
      renderWorkerStatus(status.worker);
      renderFullParallelStatus(status.full);
      updateModeCopy();
    } catch (_error) {
      client.liveWorkerReady = false;
      renderWorkerStatus({ state: "error", ready: false, message: "常驻进程状态不可用" });
    }
  }
  pollOfficialStatus().then((status) => {
    if (status) {
      $("testTotal").textContent = formatInteger(status.expected);
      loadOfficialRecord(0);
    }
  });
  const statusTimer = setInterval(() => pollOfficialStatus({ quiet: true }), STATUS_POLL_MS);
  const workerTimer = setInterval(pollLiveWorkerStatus, STATUS_POLL_MS);
  window.addEventListener("beforeunload", () => {
    clearInterval(statusTimer);
    clearInterval(workerTimer);
  });
})();
