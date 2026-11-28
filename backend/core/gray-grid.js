"use strict";

const WecgGrayGrid = (() => {
  function quantile(values, p) {
    const sorted = values.sort((a, b) => a - b);
    return sorted[Math.floor((sorted.length - 1) * p)];
  }

  function paperProfile(data, stride, crop) {
    const {left, top, right, bottom} = crop;
    const width = right - left + 1;
    const block = Math.max(48, Math.round(width / 14));
    const backgrounds = [];
    let gray = 0, count = 0;
    for (let from = left; from <= right; from += block) {
      const values = [];
      const last = Math.min(right, from + block - 1);
      for (let x = from; x <= last; x += 4) {
        for (let y = top; y <= bottom; y += 3) {
          const i = (y * stride + x) * 4;
          if (data[i + 3] < 200) continue;
          const r = data[i], g = data[i + 1], b = data[i + 2];
          if (Math.max(r, g, b) - Math.min(r, g, b) <= 18) gray++;
          count++;
          values.push(.2126 * r + .7152 * g + .0722 * b);
        }
      }
      if (!values.length) return null;
      backgrounds.push({x: (from + last) / 2, light: quantile(values, .65)});
    }
    if (gray < .94 * count || backgrounds.some(point => point.light < 70)) return null;

    const light = new Float32Array(width);
    let j = 0;
    for (let i = 0; i < width; i++) {
      const x = left + i;
      while (j < backgrounds.length - 1 && x > backgrounds[j + 1].x) j++;
      const a = backgrounds[j], b = backgrounds[j + 1];
      light[i] = !b || x <= a.x ? a.light : a.light + (b.light - a.light) * (x - a.x) / (b.x - a.x);
    }
    return light;
  }

  function restore(trace, image, crop) {
    const {data, width: stride} = image;
    const {left, top, right, bottom} = crop;
    const paper = paperProfile(data, stride, crop);
    if (!paper) return null;

    const width = right - left + 1;
    const height = bottom - top + 1;
    const normalized = new Float32Array(width * height);
    const minima = new Float32Array(width).fill(1);
    for (let y = top; y <= bottom; y++) {
      for (let x = left; x <= right; x++) {
        const i = (y * stride + x) * 4;
        const col = x - left;
        const value = data[i + 3] < 200 ? 1 :
          (.2126 * data[i] + .7152 * data[i + 1] + .0722 * data[i + 2]) / paper[col];
        normalized[(y - top) * width + col] = value;
        minima[col] = Math.min(minima[col], value);
      }
    }

    // Look for a dark foreground across the strip and suppress the lighter grid.
    // Require both masks to pass the normal trace checks and give similar curves.
    const ink = quantile(minima, .85);
    if (ink > .56) return null;
    const mask = threshold => (_, offset) => {
      const i = offset / 4;
      return normalized[(Math.floor(i / stride) - top) * width + i % stride - left] <= threshold;
    };
    try {
      const strict = trace(image, crop, mask(Math.max(.143, ink + .067)));
      const loose = trace(image, crop, mask(Math.max(.173, ink + .101)));
      const difference = strict.samples.map((value, i) => value - loose.samples[i]);
      const bias = difference.reduce((sum, value) => sum + value, 0) / difference.length;
      const error = Math.sqrt(difference.reduce((sum, value) => sum + (value - bias) ** 2, 0) / difference.length);
      const excursions = difference.filter(value => Math.abs(value - bias) > .09).length;
      const ordered = strict.samples.slice();
      const range = quantile(ordered, .995) - ordered[Math.floor((ordered.length - 1) * .005)];
      if (error > .029 || excursions > difference.length * .024 || range < .10) return null;
      return {...strict, method: "gray-grid"};
    } catch (error) {
      if (/无法连续追踪|重叠曲线/.test(error.message)) return null;
      throw error;
    }
  }

  return {restore};
})();

if (typeof module !== "undefined" && module.exports) module.exports = WecgGrayGrid;
