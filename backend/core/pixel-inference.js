"use strict";

const WecgPixelModel = (() => {
  function detector(image, calibration, model) {
    const {data, width, height} = image;
    const {radii: [a, b, radius], weights: [dark, red, horizontal, vertical, joint], bias, threshold} = model;
    const top = Math.max(0, calibration.top - radius);
    const bottom = Math.min(height - 1, calibration.bottom + radius);
    const gray = new Float32Array((bottom - top + 1) * width);
    for (let i = 0; i < gray.length; i++) {
      const pixel = (top * width + i) * 4;
      gray[i] = .2126 * data[pixel] + .7152 * data[pixel + 1] + .0722 * data[pixel + 2];
    }
    return (_, offset) => {
      if (data[offset + 3] < 200) return false;
      const i = offset / 4 - top * width;
      const x = i % width;
      const center = gray[i];
      const rowEnd = width - 1 - x;
      const colEnd = gray.length - width + x;
      const aH = Math.min(gray[i - Math.min(a, x)], gray[i + Math.min(a, rowEnd)]);
      const bH = Math.min(gray[i - Math.min(b, x)], gray[i + Math.min(b, rowEnd)]);
      const cH = Math.min(gray[i - Math.min(radius, x)], gray[i + Math.min(radius, rowEnd)]);
      const aV = Math.min(gray[Math.max(x, i - a * width)], gray[Math.min(colEnd, i + a * width)]);
      const bV = Math.min(gray[Math.max(x, i - b * width)], gray[Math.min(colEnd, i + b * width)]);
      const cV = Math.min(gray[Math.max(x, i - radius * width)], gray[Math.min(colEnd, i + radius * width)]);
      const h = middle(aH, bH, cH) - center;
      const v = middle(aV, bV, cV) - center;
      if (Math.min(h, v) < 6 && center > 112) return false;
      return dark * (180 - center) + red * (data[offset] - data[offset + 1])
        + horizontal * h + vertical * v + joint * Math.min(h, v) >= (threshold - bias) * 64;
    };
  }

  function middle(x, y, z) {
    return Math.max(Math.min(x, y), Math.min(Math.max(x, y), z));
  }

  function reconstruct(tracer, image, calibration, model) {
    try {
      return {...tracer(image, calibration), method: "rule"};
    } catch (originalError) {
      if (!/无法连续追踪|重叠曲线/.test(originalError.message)) throw originalError;
      return {...tracer(image, calibration, detector(image, calibration, model)), method: model.version};
    }
  }

  return {detector, reconstruct};
})();

if (typeof module !== "undefined" && module.exports) module.exports = WecgPixelModel;
