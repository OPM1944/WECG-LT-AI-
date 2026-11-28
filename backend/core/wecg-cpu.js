"use strict";

function createWecgCpu(model) {
  const f32 = Math.fround;
  const [conv1, conv2, conv3, hidden, output] = model.layers;

  function roundEven(value) {
    const lower = Math.floor(value);
    const fraction = value - lower;
    return fraction === 0.5 ? lower + (lower % 2 !== 0 ? 1 : 0) : Math.round(value);
  }

  function quantize(value, scale) {
    return f32(Math.min(15, Math.max(0, roundEven(f32(value / scale)))) * scale);
  }

  function convolution(values, inputChannels, length, layer, stride, scale, dualRail) {
    const {channels, kernel, weight, bias} = layer;
    const input = Float32Array.from(values, value => quantize(dualRail ? Math.abs(value) : value, scale));
    const width = Math.ceil(length / stride);
    const padding = (kernel - 1) / 2;
    const result = new Float32Array(channels * width);
    for (let dest = 0; dest < channels; dest++) {
      for (let position = 0; position < width; position++) {
        let sum = bias[dest];
        for (let source = 0; source < inputChannels; source++) {
          const weightStart = (dest * inputChannels + source) * kernel;
          for (let tap = 0; tap < kernel; tap++) {
            const index = position * stride + tap - padding;
            if (index < 0 || index >= length) continue;
            const offset = source * length + index;
            const direction = dualRail && values[offset] < 0 ? -1 : 1;
            sum += direction * input[offset] * weight[weightStart + tap];
          }
        }
        result[dest * width + position] = Math.max(0, sum);
      }
    }
    return result;
  }

  function meanMax(values, length) {
    const channels = values.length / length;
    const result = new Float32Array(channels * 2);
    for (let channel = 0; channel < channels; channel++) {
      let sum = 0;
      let max = 0;
      for (let position = 0; position < length; position++) {
        const value = values[channel * length + position];
        sum += value;
        max = Math.max(max, value);
      }
      result[channel] = sum / length;
      result[channels + channel] = max;
    }
    return result;
  }

  function linear(values, {channels, weight, bias}, scale, relu) {
    const input = Float32Array.from(values, value => quantize(value, scale));
    return Float32Array.from({length: channels}, (_, dest) => {
      let sum = bias[dest];
      for (let source = 0; source < input.length; source++) {
        sum += input[source] * weight[dest * input.length + source];
      }
      return relu ? Math.max(0, sum) : sum;
    });
  }

  const scales = Object.fromEntries(Object.entries(model.scales).map(([key, value]) => [key, f32(value)]));
  function encode(values) {
    if (values.length !== 640 || !Array.from(values).every(Number.isFinite)) {
      throw new TypeError("WECG-L3 需要 5×128 个有限数值");
    }
    const first = convolution(values, 5, 128, conv1, 2, scales.input, true);
    const second = convolution(first, 20, 64, conv2, 2, scales.conv1, false);
    const third = convolution(second, 32, 32, conv3, 1, scales.conv2, false);
    const pooled = meanMax(third, 32);
    return linear(pooled, hidden, scales.pooled, true);
  }

  function infer(values) {
    const [logit] = linear(encode(values), output, scales.fc, false);
    const score = f32(1 / (1 + Math.exp(-logit)));
    return {score, prediction: Number(score >= model.threshold), threshold: model.threshold};
  }

  infer.encode = encode;
  return infer;
}

module.exports = createWecgCpu;
