"use strict";

const {readFile} = require("node:fs/promises");
const path = require("node:path");
const {RequestError, encodedImageBytes} = require("../schemas/input");
const ecg = require("../services/ecg");

const webRoot = path.resolve(__dirname, "../../../frontend-web");
const staticFiles = new Map([
  ["/", ["index.html", "text/html; charset=utf-8"]],
  ["/classic/", ["classic.html", "text/html; charset=utf-8"]],
  ["/src/plain.css", ["src/plain.css", "text/css; charset=utf-8"]],
  ["/src/server-transport.js", ["src/server-transport.js", "text/javascript; charset=utf-8"]],
]);
const jsonLimit = 256 * 1024;
const imageLimit = encodedImageBytes + jsonLimit;
const operations = new Map([
  ["/api/analyze/waveform", {fn: ecg.analyzeWaveform, max: jsonLimit}],
  ["/api/images/calibrate", {fn: ecg.calibrateImage, max: imageLimit}],
  ["/api/images/digitize", {fn: ecg.digitizeImage, max: imageLimit}],
]);

function respond(res, status, type, body) {
  res.writeHead(status, {"Content-Type": type, "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"});
  res.end(body);
}

function json(res, status, data) {
  respond(res, status, "application/json; charset=utf-8", JSON.stringify(data));
}

async function parseBody(req, max) {
  const contentType = req.headers["content-type"]?.split(";", 1)[0].trim().toLowerCase();
  if (contentType !== "application/json") throw new RequestError(415, "content-type", "请发送 application/json。");
  const tooLarge = () => new RequestError(413, "payload-too-large", "上传的数据超过接口限制。");
  if (Number(req.headers["content-length"]) > max) throw tooLarge();
  const chunks = [];
  let size = 0;
  for await (const chunk of req.iterator({destroyOnReturn: false})) {
    size += chunk.length;
    if (size > max) throw tooLarge();
    chunks.push(chunk);
  }
  try {
    const value = JSON.parse(new TextDecoder("utf-8", {fatal: true}).decode(Buffer.concat(chunks, size)));
    if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("object expected");
    return value;
  } catch {
    throw new RequestError(400, "invalid-json", "请求必须是 UTF-8 JSON 对象。");
  }
}

function createHandler({loopbackOnly}) {
  let processingImages = 0;
  return async (req, res) => {
    let imageSlot = false;
    try {
      if (loopbackOnly && !/^(localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/i.test(req.headers.host || "")) {
        throw new RequestError(403, "host", "当前服务只接受本机访问。");
      }
      const route = req.url?.split("?", 1)[0];
      if (route === "/api/health" && req.method === "GET") {
        return json(res, 200, {status: "ok", model: ecg.modelName, backend: ecg.backend,
          checkpointSha256: ecg.modelVersion, input: ecg.inputSpec});
      }
      if (req.method === "GET" && staticFiles.has(route)) {
        const [filename, type] = staticFiles.get(route);
        const content = await readFile(path.join(webRoot, filename));
        return respond(res, 200, type, content);
      }
      const operation = operations.get(route);
      if (!operation) throw new RequestError(404, "not-found", "没有这个接口或页面。");
      if (req.method !== "POST") {
        res.setHeader("Allow", "POST");
        throw new RequestError(405, "method", "此接口使用 POST。");
      }
      if (operation.max === imageLimit) {
        if (processingImages >= 2) throw new RequestError(503, "busy", "正在处理其他图片，请稍后重试。");
        processingImages++;
        imageSlot = true;
      }
      const result = await operation.fn(await parseBody(req, operation.max));
      json(res, 200, result);
    } catch (error) {
      if (!req.complete) req.resume();
      if (error instanceof RequestError) {
        json(res, error.status, {error: {code: error.code, message: error.message}});
      } else {
        console.error("WECG-LT request failed", error.name, error.code || "");
        json(res, 500, {error: {code: "internal", message: "本机分析服务遇到错误。"}});
      }
    } finally {
      if (imageSlot) processingImages--;
    }
  };
}

module.exports = {createHandler};
