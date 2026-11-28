"use strict";

const {execFile} = require("node:child_process");
const {createHash} = require("node:crypto");
const {createReadStream} = require("node:fs");
const {access} = require("node:fs/promises");
const path = require("node:path");
const {promisify} = require("node:util");

const exec = promisify(execFile);
const dockerHost = "npipe:////./pipe/dockerDesktopLinuxEngine";
const imageTag = "ltsim:ccic";
const imageId = "sha256:ddb357ac0a4aecc20d917e7ddfb99e5945b6d9f8ca81df1668bdfd72dab20dd1";
const configId = "sha256:8e89ccbae3a91e8d12dc217685d2d6d2c48ce2367e8c4a53bd66244b5298aab8";
const archiveHash = "1b61b278a8453e6a9788cd2e54f6181c7ea35be67ecc0af92f5addc0aabe1d17";
const archiveName = "ltsim_ccic_ddb357ac0a4a.tar";

async function dockerPath() {
  const standard = path.join(process.env.ProgramFiles || "C:/Program Files", "Docker/Docker/resources/bin/docker.exe");
  const perUser = process.env.LOCALAPPDATA && path.join(process.env.LOCALAPPDATA, "Programs/DockerDesktop/resources/bin/docker.exe");
  for (const candidate of [standard, perUser].filter(Boolean)) {
    if (await access(candidate).then(() => true, () => false)) return candidate;
  }
  return null;
}

async function docker(executable, args, timeout = 12000) {
  const env = {...process.env};
  delete env.DOCKER_CONTEXT;
  delete env.DOCKER_HOST;
  const {stdout} = await exec(executable, ["--host", dockerHost, ...args], {env, timeout, windowsHide: true});
  return stdout.trim();
}

async function imageStatus(executable) {
  const id = await docker(executable, ["image", "ls", "--filter", `reference=${imageTag}`, "--no-trunc", "--format", "{{.ID}}"]);
  if (!id) return "missing";
  return id === imageId || id === configId ? "ready" : "different";
}

async function inspect(bundle) {
  const archive = path.join(bundle, "LTsim", "images", archiveName);
  const archivePresent = await access(archive).then(() => true, () => false);
  const executable = await dockerPath();
  if (!executable) return {status: "docker-missing", archivePresent};
  try {
    const system = await docker(executable, ["info", "--format", "{{.OSType}}/{{.Architecture}}"]);
    if (system !== "linux/x86_64") return {status: "incompatible", archivePresent};
    return {status: await imageStatus(executable), archivePresent};
  } catch {
    return {status: "docker-stopped", archivePresent};
  }
}

async function importImage(bundle) {
  const snapshot = await inspect(bundle);
  if (snapshot.status === "ready") return;
  if (snapshot.status !== "missing" || !snapshot.archivePresent) {
    throw Error("Docker 或镜像包未就绪，或已有不同版本的同名镜像。请重新检查环境。");
  }

  const archive = path.join(bundle, "LTsim", "images", archiveName);
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(archive)) hash.update(chunk);
  if (hash.digest("hex") !== archiveHash) throw Error("镜像校验失败，请重新解压完整软件包。");

  const executable = await dockerPath();
  const current = executable && await imageStatus(executable);
  if (current === "ready") return;
  if (current !== "missing") throw Error("Docker 状态已变化。请重新检查环境。");
  try {
    await docker(executable, ["image", "load", "--input", archive], 15 * 60 * 1000);
    if (await imageStatus(executable) !== "ready") throw Error("镜像标识不匹配");
  } catch {
    throw Error("Docker 未能完成镜像导入。请确认 Docker Desktop 正在运行且磁盘空间充足。");
  }
}

module.exports = {inspect, importImage};
