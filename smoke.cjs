"use strict";

const assert = require("node:assert/strict");
const {readFile} = require("node:fs/promises");
const path = require("node:path");
const {setTimeout: wait} = require("node:timers/promises");

module.exports = async function verifyDesktop({origin, window}) {
  const waveform = require("./examples/waveform.json");
  const {left, top, right, bottom, pixelsPerMv} = require("./examples/image-crop.json");
  const png = await readFile(path.join(__dirname, "examples/image.png"));
  const post = async (route, data) => {
    const response = await fetch(origin + route, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(data),
    });
    assert.equal(response.status, 200, route);
    return response.json();
  };

  const health = await (await fetch(origin + "/api/health")).json();
  assert.equal(health.model, "WECG-L3");
  assert.equal(health.backend, "server-cpu-strict-uint4");
  const direct = await post("/api/analyze/waveform", waveform);
  assert.equal(direct.record.score, 0.5554018020629883);
  const restored = await post("/api/images/digitize", {
    imageBase64: png.toString("base64"),
    lead: "II",
    durationSeconds: 10,
    crop: {left, top, right, bottom},
    scale: {type: "manual", pixelsPerMv},
  });
  assert.equal(restored.waveform.samples.length, 2500);
  const fromPng = await post("/api/analyze/waveform", restored.waveform);
  assert.ok(Math.abs(fromPng.record.score - 0.646384) < 0.000002);

  const evaluate = (code) => window.webContents.executeJavaScript(code);
  assert.match(await evaluate("document.title"), /WECG-LT/);
  assert.equal(await evaluate("typeof require"), "undefined");
  await evaluate('document.querySelector("[data-public-demo]").click()');
  let resultVisible = false;
  for (let attempt = 0; attempt < 35 && !resultVisible; attempt++) {
    resultVisible = await evaluate('!document.querySelector("#result").hidden');
    if (!resultVisible) await wait(100);
  }
  assert.ok(resultVisible, "the public sample opens the result page");
  await window.loadURL(origin + "/classic/");
  assert.match(await evaluate("document.title"), /WECG-LT/);
  await window.loadURL(origin + "/#professional");
  assert.equal(await evaluate('document.querySelector("#professional").hidden'), false);
  console.log("Desktop smoke passed: default, classic, professional, numeric inference and image inference.");
};
