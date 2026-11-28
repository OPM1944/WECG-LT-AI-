"use strict";

const light = (data, i) => data[i + 3] >= 200 ? .2126 * data[i] + .7152 * data[i + 1] + .0722 * data[i + 2] : 255;

function project(image, alongX, from, to, bandStart, bandEnd) {
  const {data, width} = image;
  const values = new Float64Array(to - from + 1);
  const dark = new Float64Array(values.length);
  const stride = (alongX ? 1 : width) * 4;
  const dimension = alongX ? width : image.height;
  const step = Math.max(1, Math.floor((bandEnd - bandStart) / 110));
  const count = 1 + Math.floor((bandEnd - bandStart) / step);
  for (let p = Math.max(from, 2); p <= Math.min(to, dimension - 3); p++) {
    let sum = 0, ink = 0;
    for (let b = bandStart; b <= bandEnd; b += step) {
      const i = (alongX ? b * width + p : p * width + b) * 4;
      const center = light(data, i);
      if (center < 145) ink++;
      // Compare to both sides so broad shadows do not look like thin grid lines.
      const contrast = Math.min(light(data, i - 2 * stride), light(data, i + 2 * stride)) - center;
      sum += Math.max(0, Math.min(contrast, 140));
    }
    values[p - from] = sum / count;
    dark[p - from] = ink / count;
  }
  return {values, dark};
}

function periods({values}) {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const centered = values.map(value => value - mean);
  const limit = Math.min(165, Math.floor(values.length / 4));
  const scores = new Float64Array(limit + 2);
  for (let lag = 4; lag <= limit; lag++) {
    let cross = 0, first = 0, second = 0;
    for (let i = lag; i < values.length; i++) {
      const a = centered[i], b = centered[i - lag];
      cross += a * b;
      first += a * a;
      second += b * b;
    }
    scores[lag] = first && second ? cross / Math.sqrt(first * second) : 0;
  }
  const peaks = [];
  for (let lag = 4; lag <= limit; lag++) {
    const score = scores[lag];
    if (score < .29 || score < scores[lag - 1] || score <= scores[lag + 1]) continue;
    const curvature = scores[lag - 1] - 2 * score + scores[lag + 1];
    const shift = curvature ? .5 * (scores[lag - 1] - scores[lag + 1]) / curvature : 0;
    peaks.push({pitch: lag + shift, score});
  }
  return peaks;
}

const near = (a, b, tolerance) => Math.abs(a - b) <= b * tolerance;

function axisEvidence(profile) {
  const all = periods(profile);
  const grouped = all.find(({pitch, score}) => all.some(major =>
    near(major.pitch, 5 * pitch, .035) && major.score > Math.max(.60, score + .065)) &&
    !all.some(smaller => smaller.pitch < pitch * .75 && smaller.score >= score + .12));
  const strongest = Math.max(0, ...all.map(item => item.score));
  const regular = all.find(item => item.score >= Math.max(.43, strongest - .20));
  return {grouped, regular};
}

function measureGrid(image, crop, pulseHeight) {
  const {left, top, right, bottom} = crop;
  const width = right - left + 1;
  const height = bottom - top + 1;
  const horizontal = project(image, true, left, right, top, bottom);
  const center = left + Math.round(width * .18);
  const yMargin = Math.max(95, height);
  const vertical = project(image, false, Math.max(0, top - yMargin), Math.min(image.height - 1, bottom + yMargin),
    Math.max(left, center - 115), Math.min(right, center + 115));
  const x = axisEvidence(horizontal), y = axisEvidence(vertical);
  const matches = (a, b) => a && b && near(a.pitch, b.pitch, .16);
  const grouped = [[x.grouped, y.grouped], [x.grouped, y.regular], [x.regular, y.grouped]]
    .find(([horizontal, vertical]) => matches(horizontal, vertical));
  if (grouped) return {pitchX: grouped[0].pitch, pitchY: grouped[1].pitch};
  if (matches(x.regular, y.regular) && pulseHeight) {
    // A single repeating pitch can be a small square or a five-square block.
    // Resolve that ambiguity only with an independently found calibration pulse.
    const block = [1, 5].find(size => near(y.regular.pitch * 10 / size, pulseHeight, .18));
    if (block) return {pitchX: x.regular.pitch / block, pitchY: y.regular.pitch / block};
  }
  return null;
}

function suppressGrid(trace, image, crop, grid) {
  const {left, top, right, bottom} = crop;
  const {data, width} = image;
  const stripe = (profile, pitch) => {
    // Mask only lines with evidence in this strip, never periodic guesses alone.
    const flags = new Uint8Array(profile.values.length);
    const threshold = Math.max(2, 2.8 * profile.values.reduce((a, b) => a + b, 0) / flags.length);
    for (let i = 0; i < flags.length; i++) {
      if (profile.values[i] < threshold || profile.dark[i] < .63) continue;
      if (![i - Math.round(pitch), i + Math.round(pitch), i - Math.round(5 * pitch), i + Math.round(5 * pitch)]
        .some(j => Math.max(profile.values[j - 1] || 0, profile.values[j] || 0, profile.values[j + 1] || 0) >= threshold)) continue;
      flags[i] = 1;
    }
    return flags;
  };
  const columns = stripe(project(image, true, left, right, top, bottom), grid.pitchX);
  const rows = stripe(project(image, false, top, bottom, left, right), grid.pitchY);
  if (!columns.some(Boolean) || !rows.some(Boolean)) return null;
  const isInk = (x, y, threshold) => x >= left && x <= right && y >= top && y <= bottom &&
    light(data, (y * width + x) * 4) < threshold;
  const mask = threshold => (_, offset) => {
    const pixel = offset / 4, x = pixel % width, y = Math.floor(pixel / width);
    if (!isInk(x, y, threshold)) return false;
    if (columns[x - left] && ![-2, 2].some(dx => [-1, 0, 1].some(dy =>
      !columns[x + dx - left] && !rows[y + dy - top] && isInk(x + dx, y + dy, threshold)))) return false;
    return !rows[y - top] || [-1, 1].some(dy =>
      !rows[y + dy - top] && !columns[x - left] && isInk(x, y + dy, threshold));
  };
  try {
    const recovered = trace(image, crop, mask(108));
    const comparison = trace(image, crop, mask(145));
    const rms = Math.sqrt(recovered.samples.reduce((sum, value, i) => sum +
      (value - comparison.samples[i]) ** 2, 0) / recovered.samples.length);
    return rms <= .04 ? {...recovered, method: "periodic-grid"} : null;
  } catch {
    return null;
  }
}

module.exports = {measureGrid, suppressGrid};
