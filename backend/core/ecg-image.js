"use strict";

const WecgEcgImage = (() => {
  const samplesPerWindow = 2500;

  function darkTrace(data, offset) {
    const red = data[offset], green = data[offset + 1], blue = data[offset + 2];
    const luminance = .2126 * red + .7152 * green + .0722 * blue;
    return data[offset + 3] >= 200 && luminance < 138 &&
      !(red - green > 40 && red - blue > 28 && red > 110);
  }

  function trace(image, calibration, detect = darkTrace) {
    if (!image || !image.data || image.data.length !== image.width * image.height * 4) {
      throw new Error("无法读取图片像素。");
    }
    const {left, top, right, bottom, pixelsPerMv} = calibration;
    if (![left, top, right, bottom].every(Number.isInteger) ||
        left < 0 || top < 0 || right >= image.width || bottom >= image.height) {
      throw new Error("请重新在图内框选波形。");
    }
    const width = right - left + 1;
    const height = bottom - top + 1;
    if (width < 1000 || height < 30) throw new Error("框选区域应覆盖完整 10 秒，且宽至少 1,000 像素。请使用清晰的扫描图或截图。");
    if (!Number.isFinite(pixelsPerMv) || pixelsPerMv < 12 || pixelsPerMv > image.height) {
      throw new Error("请按图中刻度重新标定 1 mV 的高度。");
    }

    const positions = new Float64Array(width).fill(NaN);
    let found = 0;
    let ambiguous = 0;
    let longestGap = 0;
    let gap = 0;
    const quarterBreaks = [false, false, false];
    for (let column = 0; column < width; column++) {
      let first = -1, last = -1, separated = false;
      const x = left + column;
      for (let y = top; y <= bottom; y++) {
        if (!detect(image.data, (y * image.width + x) * 4)) continue;
        if (first === -1) first = y;
        if (last !== -1 && y - last > 3) separated = true;
        last = y;
      }
      if (separated || (first !== -1 && last - first > height * .45)) ambiguous++;
      else if (first !== -1) {
        positions[column] = (first + last) / 2;
        found++;
      }
      if (Number.isFinite(positions[column])) {
        if (gap >= Math.max(4, Math.round(width * .0025))) {
          const fraction = (column - gap / 2) / width;
          for (let j = 0; j < quarterBreaks.length; j++) {
            if (Math.abs(fraction - (j + 1) / 4) < .017) quarterBreaks[j] = true;
          }
        }
        gap = 0;
      } else {
        gap++;
      }
      longestGap = Math.max(gap, longestGap);
    }

    if (ambiguous / width > .05) throw new Error("框内有重叠曲线或深色标记。请只框选一条 Lead II 曲线。");
    if (found / width < .95 || longestGap > Math.max(5, Math.floor(width * .008))) {
      throw new Error("无法连续追踪曲线。请检查十秒边界，或换一张波形清晰的图。");
    }
    if (quarterBreaks.every(Boolean)) {
      throw new Error("圈内在约 2.5 秒、5 秒和 7.5 秒处都有断点，可能框到了几段短导联。请找报告下方左侧标着 II 的整条长曲线。");
    }
    const direct = positions.filter(Number.isFinite).sort();
    const midpoint = Math.floor(direct.length / 2);
    const baseline = direct.length % 2 ? direct[midpoint] : (direct[midpoint - 1] + direct[midpoint]) / 2;
    let start = positions.findIndex(Number.isFinite);
    positions.fill(positions[start], 0, start);
    for (let column = start + 1; column < positions.length; column++) {
      if (!Number.isFinite(positions[column])) continue;
      const before = positions[start];
      const after = positions[column];
      for (let j = start + 1; j < column; j++) positions[j] = before + (after - before) * (j - start) / (column - start);
      start = column;
    }
    positions.fill(positions[start], start + 1);

    const samples = Float32Array.from({length: samplesPerWindow}, (_, i) => {
      const position = i * (width - 1) / (samplesPerWindow - 1);
      const j = Math.floor(position);
      const y = positions[j] + (positions[Math.ceil(position)] - positions[j]) * (position - j);
      return (baseline - y) / pixelsPerMv;
    });
    return {samples, pixelsPerMv, coverage: found / width,
      interpolatedColumns: width - found, sourceWidth: width};
  }

  return {trace};
})();

if (typeof module !== "undefined" && module.exports) module.exports = WecgEcgImage;
