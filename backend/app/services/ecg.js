"use strict";

const sharp = require("sharp");
const model = require("../../model/wecg-l3.json");
const pixelModel = require("../../model/pixel-model.json");
const createWecgCpu = require("../../core/wecg-cpu");
const {parse, extract} = require("../../core/ecg-input");
const {trace} = require("../../core/ecg-image");
const {findStandardPulse} = require("../../core/ecg-calibration");
const {restore} = require("../../core/gray-grid");
const {measureGrid, suppressGrid} = require("../../core/paper-grid");
const {reconstruct} = require("../../core/pixel-inference");
const {invalid, cropForImage, decodeBase64} = require("../schemas/input");

const modelName = "WECG-L3";
const backend = "server-cpu-strict-uint4";
const inference = createWecgCpu(model);
const inputSpec = {lead: "II", sampleRateHz: 250, unit: "mV", sampleCount: 2500};
const validSources = new Set(["raw-json", "raw-csv", "physionet-example", "digitized-ecg-image"]);

function analyzeWaveform(payload) {
  const start = performance.now();
  try {
    // Reuse the deployed browser format and feature validation on every request.
    const samples = parse(JSON.stringify({lead: payload.lead, sampleRateHz: payload.sampleRateHz,
      unit: payload.unit, samples: payload.samples}), "waveform.json");
    const {features, peaks} = extract(samples);
    const result = inference(features);
    return {record: {model: modelName, checkpointSha256: model.checkpointSha256, backend,
      input: {source: validSources.has(payload.source) ? payload.source : "raw-json", ...inputSpec},
      ...result, beatCount: peaks.length, elapsedMs: performance.now() - start, timestamp: new Date().toISOString()},
    peaks: Array.from(peaks)};
  } catch (error) {
    throw invalid(error.message, error.code || "invalid-waveform");
  }
}

async function readImage(payload) {
  const bytes = decodeBase64(payload.imageBase64);
  try {
    const image = sharp(bytes, {limitInputPixels: 10_000_000});
    const source = await image.metadata();
    const dimensions = source.autoOrient || source;
    if (dimensions.width < 1000 || dimensions.width > 6000 || dimensions.height < 30 || dimensions.height > 5000) {
      throw new Error("dimensions");
    }
    const {data, info} = await image.autoOrient().toColourspace("srgb").ensureAlpha().raw()
      .toBuffer({resolveWithObject: true});
    if (info.channels !== 4) throw new Error("channels");
    return {data, width: info.width, height: info.height};
  } catch {
    throw invalid("图片无法解码，或尺寸超出支持范围。", "image-decode");
  }
}

function verifyPaperScale(image, crop) {
  const pulse = findStandardPulse(image, crop);
  const grid = measureGrid(image, crop, pulse?.pixelsPerMv);
  if (!grid && !pulse) {
    throw invalid("图上没有足够清晰的原始网格或刻度，无法核对 10 秒和 1 mV。请上传包含原始网格和左侧刻度的完整报告。", "calibration-unverified");
  }
  const gridHeight = grid?.pitchY * 10;
  if (grid && pulse && Math.abs(pulse.pixelsPerMv - gridHeight) / gridHeight > .16) {
    throw invalid("小台阶的高度和网格对不上。请核对报告是否标有 25 mm/s 和 10 mm/mV，或重新拍正后上传。", "calibration-conflict");
  }
  const pixelsPerMv = pulse?.pixelsPerMv ?? gridHeight;
  const pixelsPerMmX = grid?.pitchX ?? pixelsPerMv / 10;
  const seconds = (crop.right - crop.left + 1) / (25 * pixelsPerMmX);
  if (Math.abs(seconds - 10) > .5) {
    throw invalid(`按原图刻度估算，蓝框约 ${seconds.toFixed(1)} 秒。请重新圈出约 10 秒的整条Ⅱ导联。`, "crop-duration");
  }
  return {pulse, grid, pixelsPerMv, durationSecondsEstimate: Math.round(seconds * 100) / 100};
}

async function calibrateImage(payload) {
  const image = await readImage(payload);
  const crop = cropForImage(payload, image);
  const {pulse, grid, pixelsPerMv, durationSecondsEstimate} = verifyPaperScale(image, crop);
  return {detected: true, marks: pulse?.marks || [], pixelsPerMv, durationSecondsEstimate,
    basis: grid ? "paper-grid" : "calibration-pulse"};
}

async function digitizeImage(payload) {
  const image = await readImage(payload);
  const crop = cropForImage(payload, image);
  const evidence = verifyPaperScale(image, crop);
  const scale = payload.scale || {};
  let pixelsPerMv, calibrationMethod;
  if (scale.type === "standard" && scale.paperSpeedMmPerSecond === 25 && scale.gainMmPerMv === 10) {
    pixelsPerMv = evidence.pixelsPerMv;
    calibrationMethod = evidence.pulse ? "standard-pulse" : "paper-grid";
  } else if (scale.type === "manual" && Number.isFinite(scale.pixelsPerMv) &&
      scale.pixelsPerMv >= 12 && scale.pixelsPerMv <= image.height) {
    if (Math.abs(scale.pixelsPerMv / evidence.pixelsPerMv - 1) > .16) {
      throw invalid("两个标记之间的高度和原图的 1 mV 刻度不符。请重新标记同一个小台阶的上下端。", "scale-mismatch");
    }
    pixelsPerMv = scale.pixelsPerMv;
    calibrationMethod = "manual";
  } else {
    throw invalid("请确认标准刻度，或提供图中 1 mV 的像素高度。", "calibration-required");
  }

  const calibration = {...crop, pixelsPerMv};
  let wave;
  try {
    wave = reconstruct(trace, image, calibration, pixelModel);
  } catch (error) {
    if (/无法连续追踪|重叠曲线/.test(error.message)) {
      try {
        wave = restore(trace, image, calibration) || (evidence.grid && suppressGrid(trace, image, calibration, evidence.grid));
      } catch (gridError) {
        throw invalid(gridError.message, "unreadable-waveform");
      }
    }
    if (!wave) throw invalid(error.message, "unreadable-waveform");
  }
  const {samples, ...derivation} = wave;
  return {waveform: {lead: inputSpec.lead, sampleRateHz: inputSpec.sampleRateHz, unit: inputSpec.unit,
    samples: Array.from(samples)}, derivation: {...derivation, calibrationMethod,
      durationSecondsEstimate: evidence.durationSecondsEstimate, scaleBasis: evidence.grid ? "paper-grid" : "calibration-pulse"}};
}

module.exports = {modelName, backend, modelVersion: model.checkpointSha256, inputSpec, analyzeWaveform, digitizeImage, calibrateImage};
