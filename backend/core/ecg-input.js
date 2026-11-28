"use strict";

function createEcgInput() {
  const sampleCount = 2500;
  const sampleRateHz = 250;
  const featureWidth = 128;
  // SciPy butter(2, [5, 20], btype="bandpass", fs=250, output="sos").
  const sections = [[0.02785976611713604, 0.05571953223427208, 0.02785976611713604, 1.0, -1.507124580857335, 0.669275232053083], [1.0, -2.0, 1.0, 1.0, -1.8578568140280542, 0.8769478981924123]];
  const steadyState = [[0.6593965825114926, -0.43210388609124395], [-0.6872563486286312, 0.6872563486286308]];
  const edge = 15;
  const f32 = Math.fround;
  const limit = (value, lo, hi) => Math.max(lo, Math.min(hi, value));
  const numberPattern = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

  function parse(text, filename, csvSampleRateHz) {
    if (typeof text !== "string" || text.length > 262144) throw new Error("心电文件应为 UTF-8 文本，大小不超过 256 KiB。");
    const source = text.replace(/^\uFEFF/, "").trim();
    let values;
    if (/\.csv$/i.test(filename)) {
      if (csvSampleRateHz !== sampleRateHz) throw new Error("请根据设备导出信息确认 CSV 的采样率为 250 Hz。");
      const lines = source.split(/\r\n|\n|\r/);
      if (lines.shift().trim() !== "lead_ii_mv") throw new Error("CSV 首行必须是 lead_ii_mv。之后每行填写一个毫伏值。");
      values = lines.map((line, i) => {
        const token = line.trim();
        if (!numberPattern.test(token)) throw new Error("CSV 第 " + (i + 2) + " 行应有一个有效数字。");
        return Number(token);
      });
    } else if (/\.json$/i.test(filename)) {
      let payload;
      try {
        payload = JSON.parse(source);
      } catch {
        throw new Error("JSON 格式有误，请检查文件。");
      }
      if (!payload || payload.lead !== "II") throw new Error("JSON 的 lead 应为 II。");
      if (payload.sampleRateHz !== sampleRateHz) throw new Error("JSON 的 sampleRateHz 应为 250。");
      if (payload.unit !== "mV") throw new Error("JSON 的 unit 应为 mV。");
      if (!Array.isArray(payload.samples)) throw new Error("JSON 的 samples 应为数字数组。");
      values = payload.samples;
    } else {
      throw new Error("请选择 CSV 或 JSON 心电文件。");
    }

    if (values.length !== sampleCount) {
      throw new Error("收到 " + values.length + " 个采样点，需要恰好 2,500 个。");
    }
    // Keep the subtraction used in centering in the finite Float32 range.
    if (values.some(value => !Number.isFinite(value) || !Number.isFinite(f32(value * 2)))) {
      throw new Error("心电采样值必须是有效的毫伏数字。");
    }
    return Float32Array.from(values);
  }

  function sosPass(values) {
    const first = values[0];
    for (let section = 0; section < sections.length; section++) {
      const [b0, b1, b2, , a1, a2] = sections[section];
      let [state0, state1] = steadyState[section].map(value => value * first);
      for (let i = 0; i < values.length; i++) {
        const input = values[i];
        const output = b0 * input + state0;
        state0 = b1 * input - a1 * output + state1;
        state1 = b2 * input - a2 * output;
        values[i] = output;
      }
    }
  }

  function bandpass(signal) {
    const padded = new Float64Array(signal.length + 2 * edge);
    padded.set(signal, edge);
    for (let i = 0; i < edge; i++) {
      padded[i] = 2 * signal[0] - signal[edge - i];
      padded[edge + signal.length + i] = 2 * signal[signal.length - 1] - signal[signal.length - 2 - i];
    }
    sosPass(padded);
    padded.reverse();
    sosPass(padded);
    return padded.reverse().subarray(edge, edge + signal.length);
  }

  function percentile(values, fraction) {
    const sorted = Float64Array.from(values).sort();
    const index = (sorted.length - 1) * fraction;
    const lower = Math.floor(index);
    return sorted[lower] + (sorted[Math.ceil(index)] - sorted[lower]) * (index - lower);
  }

  function mean(values) {
    return values.reduce((sum, value) => sum + value, 0) / values.length;
  }

  function deviation(values) {
    const average = mean(values);
    return Math.sqrt(values.reduce((sum, value) => sum + (value - average) ** 2, 0) / values.length);
  }

  function detectPeaks(signal) {
    const filtered = bandpass(signal);
    const power = filtered.map((value, i) => i ? (value - filtered[i - 1]) ** 2 : 0);
    const envelope = power.map((_, i) => {
      let sum = 0;
      for (let j = Math.max(0, i - 15); j < Math.min(power.length, i + 15); j++) sum += power[j];
      return sum * f32(1 / 30);
    });
    const height = percentile(envelope, 0.55);
    const prominence = Math.max(deviation(envelope) * 0.35, 1e-10);
    const candidates = [];
    for (let i = 1; i + 1 < envelope.length; i++) {
      if (envelope[i] < height || envelope[i - 1] >= envelope[i]) continue;
      let end = i;
      while (end + 1 < envelope.length && envelope[end + 1] === envelope[i]) end++;
      if (end + 1 < envelope.length && envelope[end + 1] < envelope[i]) candidates.push(Math.floor((i + end) / 2));
      i = end;
    }
    candidates.sort((a, b) => envelope[b] - envelope[a] || b - a);
    const spaced = [];
    for (const peak of candidates) {
      if (!spaced.some(other => Math.abs(other - peak) < 55)) spaced.push(peak);
    }
    const refined = new Set();
    for (const peak of spaced) {
      const height = envelope[peak];
      let leftMin = height;
      let rightMin = height;
      for (let i = peak - 1; i >= 0 && envelope[i] <= height; i--) leftMin = Math.min(leftMin, envelope[i]);
      for (let i = peak + 1; i < envelope.length && envelope[i] <= height; i++) rightMin = Math.min(rightMin, envelope[i]);
      if (height - Math.max(leftMin, rightMin) < prominence) continue;
      let strongest = Math.max(0, peak - 18);
      for (let i = strongest + 1; i <= Math.min(filtered.length - 1, peak + 18); i++) {
        if (Math.abs(filtered[i]) > Math.abs(filtered[strongest])) strongest = i;
      }
      refined.add(strongest);
    }
    const accepted = [];
    for (const peak of Array.from(refined).sort((a, b) => a - b)) {
      if (!accepted.length || peak - accepted[accepted.length - 1] >= 45) accepted.push(peak);
    }
    return accepted;
  }

  function interpolate(values, i) {
    const position = i * (values.length - 1) / (featureWidth - 1);
    const start = Math.floor(position);
    return f32(values[start] + (values[Math.ceil(position)] - values[start]) * (position - start));
  }

  function extract(samples) {
    if (samples.length !== sampleCount || !samples.every(value =>
      Number.isFinite(value) && Number.isFinite(f32(value * 2)))) {
      throw new Error("需要 2,500 个有效的心电采样值。");
    }
    const physical = Float32Array.from(samples);
    const baseline = f32(percentile(physical, .5));
    const signal = physical.map(value => value - baseline);
    const peaks = detectPeaks(signal);
    const aligned = peaks.filter(peak => peak >= 48 && peak + 80 <= signal.length);
    const rr = peaks.slice(1).map((peak, i) => f32((peak - peaks[i]) / sampleRateHz))
      .filter(value => value >= f32(0.28) && value <= 2);
    if (aligned.length === 0 || rr.length < 2) {
      const error = new Error("无法判读：未提取到足够的有效心搏和间期。");
      error.code = "insufficient-signal";
      throw error;
    }
    const center = f32(percentile(signal, .5));
    const centered = signal.map(value => value - center);
    const scale = f32(Math.max(percentile(centered.map(Math.abs), .99), .05));
    const normalized = centered.map(value => limit(f32(value / scale), -3, 3));
    const differences = rr.slice(1).map((value, i) => Math.abs(f32(value - rr[i])));
    const features = new Float32Array(5 * featureWidth);
    for (let i = 0; i < featureWidth; i++) {
      const beatValues = aligned.map(peak => normalized[peak - 48 + i]);
      features[i] = percentile(beatValues, .5);
      features[featureWidth + i] = deviation(beatValues);
      features[2 * featureWidth + i] = limit(f32(interpolate(rr, i) - f32(.8)) / f32(.4), -2.5, 3);
      features[3 * featureWidth + i] = limit(interpolate(differences, i) / f32(.4), 0, 3);
      features[4 * featureWidth + i] = Math.min(peaks.length, 30) / 20;
    }
    return {features, peaks};
  }

  return {parse, extract};
}

const WecgEcgInput = createEcgInput();
if (typeof module !== "undefined" && module.exports) module.exports = WecgEcgInput;
