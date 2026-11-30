# WECG-LT 现场演示迁移包

团队编号：CICC1000947  
生成时间：2026-07-22T22:21:56+08:00

## 这个包包含什么

- 当前 ECG 前端页面及卡通助手资源；
- WECG-L3 checkpoint、固定 uint4 尺度和决策阈值；
- 完整 1,537 人 test manifest、`5×128` 特征缓存和只读展示证据；
- 单人常驻 LTsim worker、1/2/5/10/20 人顺序推理与全量并行推理脚本；
- 演示依赖的 Python 源码与 LTsim license manager 程序。

payload 未压缩大小约 24.4 MiB。包内没有 `LTSIM_AUTH_CODE`、设备授权文件、Python 虚拟环境或 Docker 镜像。

## 目标机器要求

1. Linux x86_64，或启用了 Docker Desktop WSL Integration 的 WSL2 x86_64；
2. 一个可写的 `LTSimulator` 根目录；
3. Docker 与 `ltsim:ccic` 镜像；
4. Host Python 可导入 `numpy`、`scipy`、`torch`；
5. 现场有效的 LTsim 授权码。

源机器上的 `ltsim:ccic` 约 3.79 GB，镜像 ID 为：

```text
sha256:bef282fe8e4c44e8eb283ee68765691d89c4c354de441f47626c351fff1ab91b
```

## 安装

在解压后的迁移包目录运行：

```bash
./install_into_ltsimulator.sh /path/to/LTSimulator
./verify_target.sh /path/to/LTSimulator
```

安装脚本只覆盖本演示列入 manifest 的文件，不删除目标仓库中的其他内容。若目标 Python 不在常规位置：

```bash
PYTHON_BIN=/path/to/python ./verify_target.sh /path/to/LTSimulator
```

## 启动

```bash
cd /path/to/LTSimulator
export LTSIM_AUTH_CODE='现场授权码'
PYTHON_BIN=/path/to/python ./scripts/start_ecg_live_native_demo.sh
```

Linux 浏览器打开 `http://127.0.0.1:8000/`。WSL2 会额外打印 Windows 可访问的 `http://<WSL-IP>:8000/`；Windows localhost 转发失败时使用该地址。小批量点击“启动 LTsim”；全量选择“全量”后点击“预热全量池”，等全部 worker READY 再开始。

若页面或按钮不可用，在第二个终端运行：

```bash
./scripts/diagnose_ecg_live_demo.sh
```

授权码只存在于当前 shell 环境。启动容器完成授权后，worker 会立即执行 `unset LTSIM_AUTH_CODE`；迁移包不会保存它。

## 目标机没有 Docker 镜像

在源机器的迁移包目录运行：

```bash
./export_ltsim_image_separately.sh /path/to/ltsim_ccic_amd64.tar.zst
```

把镜像文件另行传到目标机，再运行：

```bash
zstd -dc ltsim_ccic_amd64.tar.zst | docker load
docker image inspect ltsim:ccic
```

镜像体积远大于演示代码，因此没有放进默认迁移包。

## 迁移后的验证顺序

```bash
./verify_target.sh /path/to/LTSimulator
cd /path/to/LTSimulator
export LTSIM_AUTH_CODE='现场授权码'
./scripts/start_ecg_live_native_demo.sh
```

`verify_target.sh` 会检查架构、Docker 镜像、license manager、checkpoint 哈希、1,537 条 test 清单、`5×128` 特征、前端证据和 Python 语法。它不会联网，也不会读取或保存授权码内容。

## 重要口径

- 单人和小批量按钮内部始终逐人执行 `batch_size=1`、one-shot；
- 全量池按 `ECG_FULL_PROCESSES × ECG_FULL_THREADS_PER_PROCESS` 预热，READY 前不读取测试记录；
- 全量按钮的多进程只缩短周转时间，不作为单样本延迟；
- 评分延迟仍引用 `gazelle_latency(bs=1)=0.18102044 s`；
- `native` 指 LTsim simulator 路径，不表述为实体光芯片测量。
