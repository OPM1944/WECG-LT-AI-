# WECG-L3 心电模型与 LTsim 仿真回放

这是 WECG-LT 的历史演示和模型验证子目录。它展示从 10 秒Ⅱ导联提取心搏特征、执行房颤二分类，以及在 LTsim 中对照验证。冻结的 1,537 条评估记录可以在本地回放，即时仿真使用单独的运行环境。最新版 WECG-LT 网页、Windows 桌面软件和微信小程序位于主项目。

## 启动本地回放

需要 Python 3.10 或更高版本。本地只读服务使用 Python 标准库。在本目录运行：

```bash
python ecg_frontend/generate_wecg_data.py
python ecg_frontend/server.py --host 127.0.0.1 --port 8000
```

打开 [本地演示页](http://127.0.0.1:8000/)，选择「完整结果回放」。生成的 `ecg_frontend/data.js` 已设为 Git 忽略项。检查它是否和原始证据同步，可运行 `python ecg_frontend/generate_wecg_data.py --check`。

## 目录

| 路径 | 内容 |
| --- | --- |
| `ecg_frontend/` | 演示页、只读服务、在线仿真调度、测试和操作手册 |
| `tools/` | 历史模型训练、量化和仿真入口 |
| `tropsign_lt/` | 上述入口依赖的仿真适配及模型模块，含心电数据预处理 |
| `outputs/rhythmtail_lt/` | 已保存的模型权重、冻结测试清单和评估摘要 |
| `scripts/` | Linux 或 WSL 下的现场仿真启动和检查脚本 |

完整回放的唯一数据源是 `ecg_frontend/assets/wecg-l3-native-test.json`。在冻结的 1,537 条测试记录上，严格 uint4 CPU 准确率为 94.14%，LTsim 软件仿真为 94.66%，分类一致率为 99.35%。结论适用于该冻结测试。

## 现场仿真与训练

现场仿真需要合法取得的 LTsim 镜像和运行时授权、适配的 Linux 或 WSL Docker 环境，以及 NumPy、SciPy 和 PyTorch。授权管理程序的路径为 `app/workspace/bitanswer/lt-simulator__LicenseManager64`，启动脚本会检查它是否可执行。还需把项目的 `qrs_organized_features.npz` 放到 `outputs/rhythmtail_lt/wecg_sw2_inspired_fast_20260720/`。这些外部文件由原实验环境提供。准备好后，先生成页面数据，再按[现场操作手册](ecg_frontend/LIVE_NATIVE_INFERENCE_RUNBOOK.md)执行。

训练脚本供阅读和实验追溯。复训需要原始数据或波形缓存、训练及验证划分，部分量化脚本还需要上一阶段权重。当前目录提供的是冻结测试清单和最终权重。

## 数据来源与发布范围

回放使用从 Chapman-Shaoxing-Ningbo 数据整理出的Ⅱ导联预览、项目标签与模型结果。预览从统一 250 Hz 的 10 秒波形中取 500 个显示点，并采用 Q16 编码。原数据由 Jianwei Zheng、Hangyuan Guo、Huimin Chu 等发布，适用 CC BY 4.0。 [PhysioNet 数据集 v1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/) · [原始 Chapman 研究](https://doi.org/10.1038/s41597-020-0386-x) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

代码和模型权重的许可证由项目权利人确定。将本目录改为公开仓库前，请团队确认代码、权重和评估衍生材料的公开范围。LTsim 环境依其原有授权取得和使用。项目用于教学和科研实验。
