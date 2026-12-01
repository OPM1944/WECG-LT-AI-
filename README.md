

# WECG-LT 房颤风险筛查

**AI-Driven ECG Analysis & Optical Computing Platform**

WECG-LT 是面向科研、教学和项目演示的心电分析软件。它可以读取数字心电波形，也可以从心电照片中还原波形，再用 WECG-L3 模型给出房颤筛查提示。项目提供网页、Windows 便携应用和微信小程序，并保留 LTsim 光计算仿真回放和现场演示入口。

## 功能

| 功能 | 说明 |
| --- | --- |
| 数字波形分析 | 导入符合规格的 JSON 或 CSV，展示心电波形、心搏位置和模型结果。 |
| 心电图片还原 | 支持 PNG 和 JPEG。框选连续的Ⅱ导联曲线后，服务核对刻度、减弱网格干扰并还原数字波形。用户确认预览后再分析。 |
| 结果与记录 | 展示筛查提示、模型得分和心电波形。手动保存的记录保存在当前客户端的本地存储中。 |
| 专业版 | 查看公开样例、参考标签、严格 uint4 推理结果和已保存的 LTsim 仿真结果。 |
| 实时 LTsim 演示 | 通过独立的 WSL 和 Docker 环境运行原工程，在光计算模拟器中重新执行公开样例。 |

模型输入为 **10 秒连续Ⅱ导联 ECG**，采样率 **250 Hz**，共 **2,500 个采样点**，单位为 **mV**。建议先点击首页的「用示例体验」，再用自己的数据测试导入流程。

## 快速开始

### 网页端

安装 Node.js 和 npm。`package.json` 要求 Node.js 20.9 及以上，服务器镜像使用 Node.js 24。在项目根目录执行以下命令。

```bash
npm install
npm start
```

浏览器打开 [大众版](https://wishes-glow-comparable-nylon.trycloudflare.com/)、[原版](https://wishes-glow-comparable-nylon.trycloudflare.com/classic/)、[专业版](https://wishes-glow-comparable-nylon.trycloudflare.com/#professional)。也可以从网页顶部切换版本。

### Windows 桌面版

1. 完整解压团队提供的 Windows x64 ZIP   下载链接  https://pan.quark.cn/s/b429cd919f6b
2. 双击 `创建桌面图标.cmd`，以后从桌面打开 **WECG-LT**。也可以直接运行 `WECG-LT.exe`。
3. 点击「用示例体验」，或导入心电照片、波形文件。

桌面版打包了模型、CPU 推理和图片处理环境，可以离线分析。日常分析和历史回放无需 Docker。需要自行打包时，先在 Windows x64 上运行 `npm install`，下载脚本指定的 `electron-v45.5.0-win32-x64.zip`，再在 PowerShell 7 中运行下面的命令。产物位于 `dist/`。 [Electron 发布页](https://github.com/electron/electron/releases/tag/v45.5.0)

```powershell
./scripts/package-windows.ps1 -ElectronZip '<Electron ZIP 的实际路径>'
```

构建含 LTsim 的完整包时，先准备 `legacy/ltsim/` 中的项目快照和镜像，再给脚本追加 `-IncludeLTsim`。Docker 安装和桌面图标的操作见 [Windows 使用说明](desktop/使用说明.txt)。

### 微信小程序

1. 用微信开发者工具导入 `frontend-wechat/`，并选择你有开发权限的 AppID。
2. 编译后，在首页运行公开样例。这个流程可以在小程序内离线体验。
3. 调用服务端处理照片或导入的波形时，把 HTTPS API 地址填入 `frontend-wechat/utils/config.js` 的 `developmentUrl` 或 `productionUrl`，并在微信公众平台配置 `request` 合法域名。 [微信合法域名配置入口](https://cloud.tencent.com/document/product/1811/123088)

### Docker 服务器部署

在 Linux 或 WSL 的 Bash 中，从项目根目录构建服务镜像。这个命令只将运行服务所需的文件送给 Docker。

```bash
tar -cf - package.json deploy/Dockerfile backend/app backend/core \
  backend/model/wecg-l3.json backend/model/pixel-model.json \
  frontend-web/index.html frontend-web/classic.html \
  frontend-web/src/plain.css frontend-web/src/server-transport.js |
  docker build -f deploy/Dockerfile --target release -t wecg-lt:web -

docker run -d --name wecg-lt-web --restart unless-stopped \
  -p 127.0.0.1:8765:8765 wecg-lt:web

curl -fsS http://127.0.0.1:8765/api/health
```

公网部署时，在 HTTPS 网关上将网页和 API 转发到该服务。示例命令把端口绑定在宿主机回环地址，适合同机反向代理。使用其他主机的网关时，需要配置网关到服务的网络路径。 [Docker 端口发布](https://docs.docker.com/engine/network/port-publishing/)

### 实时 LTsim 仿真

专业版保留历史仿真结果，可以随软件直接回放。需要现场重算时，使用含 LTsim 的工程快照和镜像，准备 WSL 2、Docker 的 Linux 容器环境、Python 依赖及有效的 LTsim 授权。在桌面版的「LTsim 仿真」菜单可以检查和导入项目镜像，再打开已经在终端启动的仿真服务。 [LTsim 恢复与启动](desktop/恢复与启动.md)

## 技术架构

```mermaid
flowchart LR
    A["数字 ECG 波形"] --> C["统一输入规格"]
    B["ECG 照片"] --> D["刻度校验、网格抑制与波形还原"]
    D --> C
    C --> E["R 峰定位、RR 间期与 5 × 128 特征"]
    E --> F["WECG-L3 严格 uint4 CPU 推理"]
    F --> G["模型得分、筛查提示与波形回顾"]
```

网页使用 HTML、CSS 和 JavaScript，由 Node.js API 同时提供静态页面与推理服务。图片解码与像素处理使用 sharp。Windows 版由 Electron 启动本机服务，微信小程序使用原生小程序页面和组件。WECG-L3 将心电事件特征送入三层一维卷积和两层线性运算，按固定阈值输出房颤二分类提示。

| 路径 | 内容 |
| --- | --- |
| `frontend-web/` | 网页及样例、检测、结果、记录和专业版界面 |
| `frontend-wechat/` | 微信小程序页面、离线样例和 API 客户端 |
| `backend/app/` | Node.js API、服务和请求校验 |
| `backend/core/`、`backend/model/` | 心电和图像预处理、CPU 推理、模型权重 |
| `desktop/`、`scripts/` | Electron 应用、Windows 打包和工程辅助脚本 |
| `deploy/` | 服务器 Dockerfile |
| `examples/`、`tests/`、`docs/` | 公开样例、回归测试和接口文档 |
| `research/`、`legacy/ltsim/` | 研发资料索引和 LTsim 环境恢复资料 |

## API 与测试

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/health` | 检查服务、权重版本和输入规格 |
| `POST /api/analyze/waveform` | 分析标准波形，返回模型得分和心搏位置 |
| `POST /api/images/calibrate` | 核对所选图片区域的时间及幅值刻度 |
| `POST /api/images/digitize` | 还原标准数字波形，供用户确认 |

在服务运行时，用仓库里的公开波形验证接口。

```bash
curl -fsS -H 'Content-Type: application/json' \
  --data-binary @examples/waveform.json \
  http://127.0.0.1:8765/api/analyze/waveform
```

运行 `npm test` 可检查后端 API、波形推理、图片处理和小程序关键流程。请求字段、文件限制及图片标定示例见 [API 文档](docs/API.md)。

## 数据来源与项目许可

`examples/` 中的波形和图片来自 Zheng、Guo、Chu 发布的 PhysioNet ECG Arrhythmia v1.0.0。示例选取 JS00001 的Ⅱ导联，重采样至 250 Hz，样例 PNG 由该波形绘制。原数据采用 CC BY 4.0。 [数据集与引用信息](https://physionet.org/content/ecg-arrhythmia/1.0.0/) · [原始论文](https://doi.org/10.1038/s41598-020-59821-7) · [PhysioNet 平台引用](https://doi.org/10.1038/s44360-026-00096-z) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

项目级许可证待确定。项目代码、模型权重及其分发范围以项目权利人发布的许可声明为准。LTsim 及其他第三方组件适用各自的许可证或授权条款。

## 开发计划

- [ ] 扩充不同心电纸版式、网格颜色和拍摄条件下的图片验证样本。
- [ ] 完善固定 HTTPS 域名部署与小程序真机联调。
- [ ] 补充 WECG-L3 CPU 推理与 LTsim 现场仿真的复现文档。

## 使用范围

WECG-LT 面向科研、教学和技术演示。模型输出仅供筛查参考，不应直接作为临床诊断依据。正式医疗应用需要另行完成安全性、有效性验证和合规评估。
