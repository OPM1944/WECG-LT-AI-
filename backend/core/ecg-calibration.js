"use strict";

const WecgCalibration = (() => {
  // Search immediately to the left of the selected strip. The standard
  // 200 ms / 1 mV pulse measures approximately 2% / 4% of a 10-second strip
  // at 25 mm/s and 10 mm/mV in an image with square pixels.
  function findStandardPulse(image, crop) {
    const span = crop.right - crop.left + 1;
    if (span < 1000 || crop.bottom - crop.top < 29 || crop.left < span * .012) return null;
    const margin = Math.ceil(span * .08);
    const startX = Math.max(0, crop.left - margin);
    const endX = Math.min(image.width - 1, crop.left + Math.round(span * .002));
    const startY = Math.max(0, crop.top - Math.ceil(span * .061));
    const endY = Math.min(image.height - 1, crop.bottom + Math.ceil(span * .008));
    const width = endX - startX + 1;
    const height = endY - startY + 1;
    const radius = Math.max(2, Math.round(span * .001));
    const maxPulseWidth = Math.ceil(span * .025);
    const minPulseWidth = Math.floor(span * .0145);
    const minPulseHeight = Math.floor(span * .031);
    const maxPulseHeight = Math.ceil(span * .049);
    const ink = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const index = ((startY + y) * image.width + startX + x) * 4;
        const r = image.data[index], g = image.data[index + 1], b = image.data[index + 2], a = image.data[index + 3];
        ink[y * width + x] = a > 199 && .213 * r + .715 * g + .072 * b < 118 && r - g < 32;
      }
    }

    const vertical = new Uint16Array(width * (height + 1));
    const horizontal = new Uint16Array(height * (width + 1));
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        let v = 0, h = 0;
        for (let offset = -radius; offset <= radius; offset++) {
          if (x + offset >= 0 && x + offset < width) v |= ink[y * width + x + offset];
          if (y + offset >= 0 && y + offset < height) h |= ink[(y + offset) * width + x];
        }
        vertical[x * (height + 1) + y + 1] = vertical[x * (height + 1) + y] + v;
        horizontal[y * (width + 1) + x + 1] = horizontal[y * (width + 1) + x] + h;
      }
    }
    const verticalRatio = (x, from, to) => {
      const offset = x * (height + 1);
      return (vertical[offset + to + 1] - vertical[offset + from]) / (to - from + 1);
    };
    const horizontalRatio = (y, from, to) => {
      const offset = y * (width + 1);
      return (horizontal[offset + to + 1] - horizontal[offset + from]) / (to - from + 1);
    };

    const candidates = [];
    const spacing = Math.max(3, radius * 2 + 1);
    for (let top = spacing; top + minPulseHeight + spacing < height; top++) {
      for (let left = 0; left + minPulseWidth < width; left++) {
        if (horizontalRatio(top, left, left + minPulseWidth - 1) < .84) continue;
        if (verticalRatio(left, top + spacing, top + minPulseHeight - spacing) < .87) continue;
        if (verticalRatio(left, top - spacing, top - 1) > .48) continue;
        for (let right = left + minPulseWidth; right <= left + maxPulseWidth && right < width; right++) {
          if (horizontalRatio(top, left, right) < .88) continue;
          if (verticalRatio(right, top - spacing, top - 1) > .48) continue;
          if (verticalRatio(right, top + spacing, top + minPulseHeight - spacing) < .87) continue;
          for (let bottom = top + minPulseHeight; bottom <= top + maxPulseHeight && bottom + spacing < height; bottom++) {
            if (startY + bottom < crop.top - radius || startY + bottom > crop.bottom + radius) continue;
            const edges = Math.min(verticalRatio(left, top + spacing, bottom), verticalRatio(right, top + spacing, bottom));
            if (edges < .88 || verticalRatio(left, bottom + 1, bottom + spacing) > .48 ||
                verticalRatio(right, bottom + 1, bottom + spacing) > .48) continue;
            const inner = horizontalRatio(bottom, left + spacing, right - spacing);
            if (inner > .58) continue;
            const shape = edges + horizontalRatio(top, left, right) - .24 * inner;
            const size = Math.abs((bottom - top) / span - .04) + Math.abs((right - left) / span - .02);
            candidates.push({x: left, top, bottom, right, score: shape - 12 * size});
          }
        }
      }
    }
    if (!candidates.length) return null;
    candidates.sort((a, b) => b.score - a.score);
    const best = candidates[0];
    const conflict = candidates.some(next => best.score - next.score < .12 &&
      (Math.abs(next.top - best.top) > minPulseHeight / 3 || Math.abs(next.x - best.x) > minPulseWidth / 2));
    if (conflict) return null;

    // Top and bottom from the matched plateau and the ends of both rising edges.
    // Compensate for the matching band around the strokes using their real pixels.
    const center = Math.round((best.x + best.right) / 2);
    let plateauTop = best.top;
    for (let y = best.top - radius; y <= best.top + radius; y++) {
      if (ink[y * width + center]) { plateauTop = y; break; }
    }
    const feet = [best.x, best.right].map(x => {
      for (let y = Math.min(height - 1, best.bottom + radius); y >= best.bottom - radius; y--) {
        for (let offset = -radius; offset <= radius; offset++) {
          if (x + offset >= 0 && x + offset < width && ink[y * width + x + offset]) return y;
        }
      }
      return best.bottom;
    });
    const foot = Math.round((feet[0] + feet[1]) / 2);
    return {
      marks: [{x: startX + best.x, y: startY + plateauTop}, {x: startX + best.x, y: startY + foot}],
      pixelsPerMv: foot - plateauTop,
    };
  }

  return {findStandardPulse};
})();

if (typeof module !== "undefined" && module.exports) module.exports = WecgCalibration;
