"use strict";

class RequestError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

const invalid = (message, code = "invalid-input") => new RequestError(422, code, message);
const imageBytes = 12 * 1024 ** 2;
const encodedImageBytes = 4 * Math.ceil(imageBytes / 3);

function cropForImage(payload, image) {
  if (payload.lead !== "II" || payload.durationSeconds !== 10) {
    throw invalid("请确认图片选框为连续 10 秒的Ⅱ导联。", "lead-or-duration");
  }
  const {left, top, right, bottom} = payload.crop || {};
  if (![left, top, right, bottom].every(Number.isSafeInteger) || left < 0 || top < 0 ||
      right >= image.width || bottom >= image.height || right - left + 1 < 1000 || bottom - top + 1 < 30) {
    throw invalid("请在图内框选一整条曲线，选框至少需要 1,000 × 30 像素。", "invalid-crop");
  }
  return {left, top, right, bottom};
}

function decodeBase64(value) {
  if (typeof value !== "string" || value.length === 0 || value.length > encodedImageBytes ||
      value.length % 4 !== 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(value)) {
    throw invalid("请提供有效的 PNG 或 JPG Base64 图片，原文件最多 12 MB。", "invalid-image");
  }
  const bytes = Buffer.from(value, "base64");
  const png = bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
  const jpeg = bytes.length >= 3 && bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255;
  if (bytes.length > imageBytes || (!png && !jpeg)) throw invalid("请提供 12 MB 以内的 PNG 或 JPG 图片。", "invalid-image");
  return bytes;
}

module.exports = {RequestError, invalid, cropForImage, decodeBase64, encodedImageBytes};
