"use strict";

const {app, BrowserWindow, dialog, Menu, session, shell} = require("electron");
const path = require("node:path");
const ltsim = require("./lt-sim.cjs");

const smoke = process.argv.includes("--wecg-smoke-test");
const dockerMode = process.argv.includes("--wecg-check-ltsim") ? "check"
  : process.argv.includes("--wecg-import-ltsim") ? "import" : null;
const bundle = path.dirname(process.execPath);
const bindAddress = "127.0.0.1";
const desktopPort = 18765;
const citationHosts = new Set(["physionet.org", "www.kaggle.com"]);

let server;
let window;
let dockerAction = false;

async function manageDocker() {
  if (dockerAction) return;
  dockerAction = true;
  const statusMessages = {
    "docker-missing": "请先安装 Windows 版 Docker Desktop。",
    "docker-stopped": "请开启 Docker Desktop，并切换到 Linux 容器模式。",
    incompatible: "LTsim 归档使用 Linux x86-64 镜像，当前 Docker 环境不匹配。",
    ready: "LTsim 镜像已就绪。实时仿真还需要 WSL 工程和 LTsim 授权。",
    different: "已存在不同版本的 ltsim:ccic 镜像。请保留原镜像并核对版本。",
    missing: "当前 Docker 缺少 ltsim:ccic 镜像。",
  };
  try {
    const {status, archivePresent} = await ltsim.inspect(bundle);
    const canImport = status === "missing" && archivePresent;
    const message = statusMessages[status] + (status === "missing" && !archivePresent ? " 请解压含 LTsim 的完整软件包。" : "");
    const {response} = await dialog.showMessageBox(window, {
      title: "LTsim 仿真环境",
      type: "info",
      message,
      detail: canImport ? "镜像约 3.8 GB。校验和导入需要几分钟。" : undefined,
      buttons: canImport ? ["关闭", "导入包内镜像"] : ["关闭"],
      defaultId: 0,
      cancelId: 0,
    });
    if (!canImport || response !== 1) return;
    if (!window.isDestroyed()) window.setProgressBar(2);
    try {
      await ltsim.importImage(bundle);
    } finally {
      if (!window.isDestroyed()) window.setProgressBar(-1);
    }
    await dialog.showMessageBox(window, {type: "info", message: statusMessages.ready});
  } catch (error) {
    dialog.showErrorBox("LTsim 环境检查", error.message);
  } finally {
    dockerAction = false;
  }
}

async function openLiveDemo() {
  const url = "http://127.0.0.1:8000/";
  try {
    const response = await fetch(url + "api/health", {redirect: "error", signal: AbortSignal.timeout(2500)});
    const health = await response.json();
    if (!response.ok || health.format !== "wecg_frontend_api_v1" || health.liveNativeEnabled !== true) {
      throw Error("LTsim service inactive");
    }
    await shell.openExternal(url);
  } catch {
    await dialog.showMessageBox(window, {
      type: "info",
      message: "现场仿真服务尚未启动。",
      detail: "请按完整包中 LTsim/恢复与启动.md 恢复 WSL 工程，配置本机授权后启动仿真。",
    });
  }
}

function isCitation(url) {
  const parsed = URL.parse(url);
  return parsed?.protocol === "https:" && citationHosts.has(parsed.hostname);
}

function createWindow(origin) {
  const browser = new BrowserWindow({
    title: "WECG-LT 房颤风险筛查",
    icon: path.join(bundle, "WECG-LT-icon.ico"),
    width: 1210,
    height: 850,
    minWidth: 700,
    minHeight: 540,
    backgroundColor: "#f2f6f4",
    show: false,
    webPreferences: {sandbox: true, contextIsolation: true, nodeIntegration: false},
  });
  browser.setMenu(Menu.buildFromTemplate([
    {label: "软件", submenu: [{label: "退出", role: "quit"}]},
    {label: "LTsim 仿真", submenu: [
      {label: "检查与导入 Docker 镜像", click: manageDocker},
      {label: "打开已启动的现场仿真", click: openLiveDemo},
    ]},
  ]));
  browser.webContents.on("will-navigate", (event, url) => {
    if (URL.parse(url)?.origin === origin) return;
    event.preventDefault();
    if (isCitation(url)) void shell.openExternal(url).catch(console.error);
  });
  browser.webContents.setWindowOpenHandler(({url}) => {
    if (isCitation(url)) void shell.openExternal(url).catch(console.error);
    return {action: "deny"};
  });
  return browser;
}

async function run() {
  if (dockerMode) {
    if (dockerMode === "import") await ltsim.importImage(bundle);
    console.log(JSON.stringify(await ltsim.inspect(bundle)));
    app.quit();
    return;
  }
  const {start} = require("./backend/app/main.js");
  server = await start({host: bindAddress, port: smoke ? 0 : desktopPort});
  const origin = `http://${bindAddress}:${server.address().port}`;
  const browserSession = session.defaultSession;
  browserSession.setPermissionCheckHandler(() => false);
  browserSession.setPermissionRequestHandler((_contents, _permission, respond) => respond(false));
  browserSession.webRequest.onBeforeRequest({urls: ["http://*/*", "https://*/*"]}, ({url}, respond) => {
    respond({cancel: URL.parse(url)?.origin !== origin});
  });

  window = createWindow(origin);
  await window.loadURL(origin);
  if (smoke) {
    await require("./smoke.cjs")({origin, window});
    app.quit();
  } else {
    window.show();
  }
}

if (!smoke && !dockerMode && !app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.commandLine.appendSwitch("disable-background-networking");
  app.on("second-instance", () => {
    if (!window) return;
    if (window.isMinimized()) window.restore();
    window.focus();
  });
  app.on("window-all-closed", () => app.quit());
  app.on("before-quit", () => {
    server?.close();
    server?.closeAllConnections();
  });
  app.whenReady().then(run).catch(error => {
    console.error(error);
    if (!smoke && !dockerMode) {
      const message = error.code === "EADDRINUSE"
        ? `本机端口 ${desktopPort} 已被占用。请关闭占用该端口的程序，然后重新打开 WECG-LT。`
        : "无法启动本机分析服务。请完整解压软件压缩包后再打开 WECG-LT.exe。";
      dialog.showErrorBox("WECG-LT 启动失败", message);
    }
    app.exit(1);
  });
}
