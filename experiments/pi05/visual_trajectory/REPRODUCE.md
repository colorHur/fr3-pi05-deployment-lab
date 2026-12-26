# 复现实验

[实验结果](README.md) · [视觉条件](VISUAL.md) · [轨迹建模](TRAJECTORY.md) · [运行环境](results/environment.json)

全部命令从仓库根目录运行。代码复用上一级目录的动作专家和分段读出头，以及 openloop 目录的旋转积分。使用脚本入口可以自动配置导入路径。完整重跑会更新本地 results 下对应的文件，建议使用独立工作副本。

## 只复核公开结果

```bash
python3 experiments/pi05/visual_trajectory/audit_results.py
```

Python 3.10+ 标准库即可。脚本根据逐帧误差复算三组种子的均值和胜出帧数，根据逐次同步计时复算分位数与加速比，再从逐步 RMSE 和载荷布局校验轨迹统计。该步骤读取已发布的统计记录。要重建原始模型输出，需运行下方训练脚本。

## 轨迹模型与打包实验

推荐 Python 3.11。CPU 即可。脚本下载约 21 MB 的固定版本 Lift 演示和公开验证窗口并核验 SHA-256，训练 15 组编码矩阵，验证 18 组载荷配置，运行 8 项单测。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
LAB=experiments/pi05/visual_trajectory
python -m pip install -r "$LAB/requirements.txt"
bash "$LAB/reproduce.sh" trajectory
```

若只运行 CPU 实验，可以提前安装匹配的 PyTorch CPU wheel。图表使用 Noto Sans CJK 中文字体。重建轨迹时不会请求 π0.5 权重或视频。

## 视觉条件蒸馏与 CUDA Graph

使用支持 BF16 的 NVIDIA GPU 和兼容的 CUDA 版 PyTorch。以下命令沿用上面的环境。首次运行下载公开模型的指定分片、分词器及两段视频。建议预留 15 GB 可用空间。网络请求需支持 HTTP Range。

```bash
LAB=experiments/pi05/visual_trajectory
bash "$LAB/reproduce.sh" fetch
bash "$LAB/reproduce.sh" visual
bash "$LAB/reproduce.sh" audit
```

- [输入脚本](fetch_inputs.py) 固定了视频、分词器及词表行的摘要。模型固定在 [LeRobot π0.5 Base 22c30e5](https://huggingface.co/lerobot/pi05_base/tree/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0)。前缀缓存位于 `~/.cache/fr3-pi05-prefix`，动作专家位于 `~/.cache/fr3-pi05-expert`。中断时可重跑 fetch 复用已下载的分片。
- [分层推理](prefix.py) 先运行视觉塔，再生成有效长度 401 的前缀。原始视频、训练头、KV、逐样本预测均在本地生成或下载，不随仓库分发。若公共来源不可用，请参照 [输入清单](fetch_inputs.py) 将同版本文件放入实验目录。
- [训练](visual.py) 与 [动态输入计时](replay.py) 先后运行。最后校验头形状、数值、相同输入一致性、图重放和分位数。时延受硬件、软件栈与系统负载影响。硬件换代后应对照相同运行中的基线。
- 视觉前缀单独批处理。原实验视觉塔、语言主干、蒸馏阶段的 PyTorch 峰值分配分别约 548、1,355 和 1,676 MiB。这些数字不含桌面和驱动开销，也不代表全模型常驻显存。
