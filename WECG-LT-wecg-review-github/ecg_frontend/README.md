# WECG-LT ECG 现场演示

这是 WECG-L3 的本地演示页，覆盖两条互不混淆的路径：

- 完整结果回放：读取 1,537 人的 Chapman 固定测试结果；
- 现场 native：1 / 2 / 5 / 10 / 20 由常驻 LTsim worker 顺序执行；全量由 `numWorkers×1` 独立进程并行周转。两种方式都保持逐人 `bs=1`、one-shot。

页面显示真实 Lead II 波形、AFIB 风险输出、全量指标、逐人遍历、5-MVM 网络动画及本场执行日志。全量执行期间，各分片最新完成的 blind record 会随心跳驱动波形和结果窗口持续更新；参考标签不参与该动画。完整测试证据只读，现场新结果写入独立 session。

## 只读启动

在仓库根目录先生成页面数据，再启动只读服务。

```bash
python ecg_frontend/generate_wecg_data.py
python ecg_frontend/server.py --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000/`。默认服务读取：

- `ecg_frontend/assets/wecg-l3-native-test.json`；
- `outputs/rhythmtail_lt/splits/chapman_test.txt`；
- `outputs/rhythmtail_lt/wecg_twin_tailrisk_20260720/l3/best.pt`。

证据文件包含完整 1,537 人顺序、strict/native 输出和 500 点 Lead II 预览。服务器会校验记录数量、索引、manifest 顺序与 WECG-L3 模型合同。

## 现场 native 启动

```bash
cd /path/to/LTSimulator
export LTSIM_AUTH_CODE='你的授权码'
bash scripts/start_ecg_live_native_demo.sh
```

在 WSL2 中，脚本会自动改为监听 `0.0.0.0`，并同时打印两个地址：

- WSL 内部健康检查：`http://127.0.0.1:8000/api/health`；
- Windows 浏览器备用地址：`http://<WSL-IP>:8000/`。

Windows 的 `localhost` 转发不可用时，直接使用脚本打印的 WSL-IP 地址。启动终端必须一直保持打开。可在第二个 WSL 终端运行：

```bash
bash scripts/diagnose_ecg_live_demo.sh
```

若 WSL interop 可用，服务通过健康检查后还会尝试自动打开 Windows 默认浏览器；设置 `ECG_DEMO_AUTO_OPEN_BROWSER=0` 可关闭这一行为。不要在 Windows 资源管理器中双击 `.sh`，必须从 WSL 终端运行，才能看到逐项检查和失败原因。

脚本可从 Bash 或 Zsh 运行，不依赖个人 `~/.zshrc`。若自动选择的 Python 不合适：

```bash
PYTHON_BIN=/path/to/python bash scripts/start_ecg_live_native_demo.sh
```

网页中选择 1 / 2 / 5 / 10 / 20 时，先点击“启动 LTsim”。容器、授权、WECG-L3 checkpoint、QRS/RR 特征和 5 个 MVM cache 完成预热后，状态会变成 `READY`。

选择“全量”后使用独立的“预热全量池”窗口。页面会先释放单条常驻 worker，再按 `ECG_FULL_PROCESSES × ECG_FULL_THREADS_PER_PROCESS` 启动全部 LTsim worker。每个 worker 完成授权、模型加载、MVM cache 构建和一次合成输入热身后写入 READY；此时测试记录尚未开始。窗口显示全部 READY 后，再点击主按钮释放整个池开始全量遍历。无论哪种方式，每位患者仍独立执行一次 `batch_size=1`、one-shot native forward。

全量并行度默认为本机 `nproc`（当前机器为 32），也可以显式固定：

```bash
ECG_FULL_PROCESSES=24 ECG_FULL_THREADS_PER_PROCESS=1 \
  bash scripts/start_ecg_live_native_demo.sh
```

上例会在页面显示 `24 workers × 1 thread` 和 `READY 0/24 … 24/24`。若改为 `6×4`，则设置 `ECG_FULL_PROCESSES=6 ECG_FULL_THREADS_PER_PROCESS=4`；页面、后端状态和实际 worker 配置会同步变化。

现场 session 写入：

```text
outputs/rhythmtail_lt/live_native_demo/
```

每条 session 都带时间戳、request nonce、checkpoint 哈希和结果哈希，不修改完整测试证据。

## 离线数据

生成浏览器离线 payload：

```bash
python ecg_frontend/generate_wecg_data.py
```

只检查是否同步：

```bash
python ecg_frontend/generate_wecg_data.py --check
```

`data.js` 由 `assets/wecg-l3-native-test.json` 生成；两者必须包含相同的 1,537 条 WECG-L3 记录。

## 最终模型与测试结果

- 模型：WECG-L3；
- checkpoint：`outputs/rhythmtail_lt/wecg_twin_tailrisk_20260720/l3/best.pt`；
- SHA-256：`890c0dedde017dfc10bb0efc315d246ebcd6aaf1b7414df6e393f071ee7796bb`；
- 11,769 参数；
- 318,768 光学 MAC；
- 3 个 Conv MVM + 2 个 Linear MVM；
- Conv/Linear 光计算占比 100%，电域矩阵 MAC 为 0；
- `gazelle_latency(bs=1)=0.18102044 s`；
- strict uint4：1,447 / 1,537 = 94.1444%；
- native LTsim one-shot：1,455 / 1,537 = 94.6649%；
- native sensitivity 97.0037%，specificity 94.1732%，Macro-F1 91.5094%。

native 表示 LTsim 原生模拟器执行，不代表物理芯片实测。Gazelle 数值是比赛评分接口口径；页面不会把多进程全量周转时间写成单样本延迟。

## 模型流程

```text
Lead II 10 s
→ 设备侧 R-peak / RR 节律整理，得到 5×128 序列
→ Conv1 5→20
→ Conv2 20→32
→ Conv3 32→40
→ 固定 mean/max 归约为 80-D
→ Linear 80→48
→ Linear 48→1
→ 固定阈值 0.385
```

所有可训练 Conv/Linear 均进入 LTsim。R-peak/RR 整理、ReLU、固定统计归约和阈值比较不包含可训练矩阵乘法。

训练阶段使用长时域教师蒸馏、固定量程 uint4 QAT 和 Gazelle 孪生误差微调；这些训练辅助不会增加部署层数或推理 shots。

## 验证

```bash
node --check ecg_frontend/app.js
node --check ecg_frontend/data.js
python -m py_compile \
  ecg_frontend/server.py \
  ecg_frontend/live_native.py \
  ecg_frontend/generate_wecg_data.py \
  tools/ecg_wecg_live_native_worker.py \
  tools/run_ecg_wecg_live_full_parallel.py
python ecg_frontend/generate_wecg_data.py --check
python -m pytest -q ecg_frontend/test_server.py
```

现场操作步骤见 `LIVE_NATIVE_INFERENCE_RUNBOOK.md`。
