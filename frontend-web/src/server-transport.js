"use strict";

const WecgApi = (() => {
  async function post(route, data) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 30_000);
    let response, result;
    try {
      response = await fetch(route, {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(data), signal: controller.signal});
      result = await response.json();
    } catch {
      throw new Error(controller.signal.aborted ? "分析用时太长，请重试。" :
        "连不上分析服务。请确认电脑上的服务已启动，然后重试。");
    } finally {
      clearTimeout(timer);
    }
    if (!response.ok) throw new Error(result.error?.message || "服务没有完成分析。");
    return result;
  }

  function encodeImage(file) {
    return new Promise((resolve, reject) => {
      if (!file) { reject(new Error("请先选择一张心电图片。")); return; }
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(",", 2)[1]);
      reader.onerror = () => reject(new Error("无法读取这张图片。"));
      reader.readAsDataURL(file);
    });
  }

  return {post, encodeImage};
})();
