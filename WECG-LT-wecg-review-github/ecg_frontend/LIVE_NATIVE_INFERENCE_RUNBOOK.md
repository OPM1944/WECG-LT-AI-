# WECG-L3 现场 LTsim 推理操作手册

## 1. 现场执行内容

```text
一名患者的 10 秒 Lead II ECG
→ 固定节律整理得到 5×128 输入
→ WECG-L3 的 5 个 LTsim MVM
→ AFIB score
→ 与固定阈值 0.385 比较
→ AFIB 风险提示 / 未见 AFIB 风险提示
```

每名患者只执行一次 native shot。选择 2、5、10、20 时，常驻 worker 按顺序运行独立的 `batch_size=1` 推理；选择全量时，进程数与线程数来自启动配置，各 worker 分别处理 round-robin 分片。患者不会被组成大 batch。

## 2. 赛前启动

```bash
cd /path/to/LTSimulator
export LTSIM_AUTH_CODE='你的授权码'
bash scripts/start_ecg_live_native_demo.sh
```

启动脚本不依赖个人 `~/.zshrc`。若需要指定 Python：

```bash
PYTHON_BIN=/path/to/python bash scripts/start_ecg_live_native_demo.sh
```

正常启动后终端会显示：

```text
WECG-L3 ECG frontend: http://127.0.0.1:8000/
```

浏览器打开 `http://127.0.0.1:8000/`。

### WSL2 与 Windows 浏览器

WSL 下不要双击 `.sh` 文件，应在 WSL 终端中执行并保持终端打开。新版脚本会自动监听 `0.0.0.0`，同时打印类似下面的地址：

```text
[URL ] Inside WSL:       http://127.0.0.1:8000/
[URL ] Windows fallback: http://172.xx.xx.xx:8000/
```

先在第二个 WSL 终端确认服务：

```bash
curl http://127.0.0.1:8000/api/health
bash scripts/diagnose_ecg_live_demo.sh
```

若健康检查成功而 Windows 的 `http://localhost:8000/` 失败，使用脚本打印的 `http://<WSL-IP>:8000/`。浏览器还可直接访问 `http://<WSL-IP>:8000/api/health`：能看到 JSON 就说明网络已通，剩余问题在页面或 LTsim worker。

新版启动脚本在 WSL interop 可用时会等待 `/api/health` 就绪，然后尝试自动打开 Windows 默认浏览器。若不希望自动打开，使用：

```bash
ECG_DEMO_AUTO_OPEN_BROWSER=0 bash scripts/start_ecg_live_native_demo.sh
```

## 3. 推荐现场流程

1. 页面自动进入“现场 native”模式；若没有，手动切换。
2. 点击“启动 LTsim”。
3. 等待 `READY · 模型已常驻`。
4. 起始记录保持 Test 2，人数选择 1。
5. 点击“现场推理 1 人”。
6. 页面先展示 ECG 波形，随后显示本次新生成的 native score、风险提示、session ID 和 proof 短哈希。
7. 如需对比两种输出，把起始记录和数量改为事先彩排过的组合；不要在现场临时寻找样本。

全量遍历采用单独流程：

1. 人数选择“全量”；
2. 点击“预热全量池”；
3. 等待窗口从 `PREWARM x/N` 变为 `READY N/N`；
4. 点击主按钮“开始全量”；
5. READY 前不会读取测试记录；开始后窗口图会随各 worker 的完成心跳持续更新。

比赛延迟引用 `gazelle_latency(bs=1)=0.18102044 s`。容器冷启动、模型载入和页面交互时间不冒充评分接口延迟；页面另行显示实际 native worker 返回时间。

## 4. 现场口播

> 现在载入的是固定测试清单中的一条 10 秒 Lead II 心电。页面先显示波形，不把参考标签交给现场推理接口。点击后，常驻 LTsim worker 会重新执行一次 batch size 为 1 的 WECG-L3 前向，每位患者只采一次结果。分数返回后再与训练阶段确定的阈值比较，给出房颤风险提示。下方 1,537 人结果是已经完成的完整测试，现场新推理和完整结果分别保存。

## 5. 如何证明是现场新执行

每次推理都会新建：

```text
outputs/rhythmtail_lt/live_native_demo/<timestamp>_testXXXX_<nonce>/
├── contract.json
├── ltsim_progress.jsonl
├── ltsim_summary.json
├── native_command.log
├── provenance.json
├── public_response.json
└── selected_record.txt
```

页面显示 `现场生成 · proof <16位短哈希>`。完整指纹、request nonce、checkpoint 哈希和结果文件哈希保存在 `provenance.json`。它用于说明本轮运行产生了新文件，不表述成密码学防篡改证明。

网页公开响应不含 target；全量结果浏览页才显示完整测试标签。

## 6. 批量与全量

- 1 / 2 / 5 / 10 / 20：同一个常驻 worker 依次执行独立 bs=1 请求；
- 全量：默认 `nproc workers × 1 thread`，也可用 `ECG_FULL_PROCESSES` 和 `ECG_FULL_THREADS_PER_PROCESS` 指定，从 Test 1 round-robin 覆盖 1,537 人；
- 全量预热窗口显示实际配置和 READY 数，全部 READY 后才允许释放推理；
- 全量运行时，页面按心跳切换到刚完成样本的真实 Lead-II 波形与 native 结果；该数据流不携带 target；
- 多进程并行只缩短全量周转时间，不能作为单样本延迟；比赛延迟仍是 `gazelle_latency(bs=1)=0.18102044 s`；
- 全量运行状态、各分片日志和合并结果写入 `outputs/rhythmtail_lt/live_native_demo/full_runs/`；
- 现场展示建议只跑 1–2 人；
- 全量按钮用于功能完整性和赛后复核，不建议在短时现场环节等待跑完。

## 7. 常见故障

### 页面显示现场 native 未就绪

```bash
test -n "$LTSIM_AUTH_CODE" && echo AUTH_OK
docker image inspect ltsim:ccic >/dev/null && echo IMAGE_OK
sha256sum outputs/rhythmtail_lt/wecg_twin_tailrisk_20260720/l3/best.pt
```

正确 checkpoint 哈希：

```text
890c0dedde017dfc10bb0efc315d246ebcd6aaf1b7414df6e393f071ee7796bb
```

### 8000 端口被占用

```bash
ECG_DEMO_PORT=8010 bash scripts/start_ecg_live_native_demo.sh
```

浏览器改为 `http://127.0.0.1:8010/`。

### WSL 启动脚本立即退出且旧版本没有提示

新版脚本会逐项显示 Python、checkpoint、特征、Docker daemon、镜像和授权变量。也可以独立运行：

```bash
bash scripts/diagnose_ecg_live_demo.sh
```

最常见原因是 Docker Desktop 没有为当前 WSL 发行版开启集成，或 `ltsim:ccic` 镜像位于另一个 Docker context。

### LTsim 请求失败

保留页面和终端错误，不把完整结果回放说成现场新推理。修复授权或 Docker 后重新点击“启动 LTsim”。完整测试证据不会被修改。

### 全量按钮刚点时仍然卡顿

确认全量窗口已经显示 `READY N/N`，而不是只预热了上方的单条 worker。两种预热对应不同运行池，且互斥：单条按钮只驻留一个 worker；“预热全量池”会驻留配置中的全部 worker。若 READY 长时间不增长，查看窗口给出的 run directory，再检查其中的 `logs/shard_XX.log`。

## 8. 结束

启动终端按 `Ctrl+C`。服务会同时关闭常驻 LTsim 容器和正在运行的全量进程池；已生成的现场 session 与分片日志保留。也可在页面停止当前全量任务或点击“关闭 LTsim”。
