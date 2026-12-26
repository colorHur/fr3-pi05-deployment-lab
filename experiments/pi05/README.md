# π0.5 动作专家的推理优化与残差蒸馏

[视频条件蒸馏、CUDA Graph 与轨迹压缩](visual_trajectory/README.md) · [复算实测数据](visual_trajectory/REPRODUCE.md)

[进阶实验 · 分段蒸馏](heads.md) · [真实窗口诊断](../openloop/README.md) · [返回 FR3 项目](../../README.md) · [中文技术讲义](lecture.md) · [面试追问与案例](interview.md) · [复算脚本](audit.py)

**两个问题，两个对照。** 保留十步积分，能否通过减少 GPU 调度开销提速？只做两步积分，能否用小网络预测少走八步造成的偏差？

![左图为十步常规执行与 CUDA Graph 的配对延迟，右图为不同训练方案在三种前缀长度上的误差](overview.png)

实验使用 [LeRobot π0.5 Base 固定版本](https://huggingface.co/lerobot/pi05_base/tree/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0) 的 208 个张量，含 18 层动作专家、动作投影、时间 MLP 和归一化，共 430,098,464 个参数。视觉语言主干产生的键值缓存用标准正态随机张量代替，全部位置有效。输出是 50 × 32 内部动作块。计时不含相机、视觉语言前向、网络和 FR3 控制。此处的误差衡量对教师输出的逼近程度。

## 一分钟复算

在仓库根目录运行，使用 Python 3.10+ 标准库。

```bash
python3 experiments/pi05/audit.py
python3 -m unittest discover -s experiments/pi05 -p 'test_*.py' -v
```

脚本从逐次计时重算 P50、P95，从[逐输入误差](results/paired-mse.json)重算各组 MSE、相对降幅和配对改善数。它核对随仓库发布的汇总。如需从动作张量开始复算，请使用下方 GPU 流程。

## 推理延迟

**第一轮逐项改变实现。** batch 1，64 个合成前缀 token。单组固定输入预热 3 次，FP32 计 10 次，其余 20 次。每次等待 GPU 完成。表中显存为当时 PyTorch 已分配峰值，可能包含其他存活张量。

| 实现 | P50 / P95 (ms) | 峰值 (MiB) |
|---|---:|---:|
| FP32 显式注意力，10 步 | 161.43 / 166.07 | 1657 |
| BF16 显式注意力，10 步 | 138.12 / 161.68 | 834 |
| 再缓存时间调制参数，10 步 | 126.68 / 136.52 | 836 |
| 再使用 SDPA，10 步 | 110.22 / 112.46 | 835 |
| 同配置，5 步 | 54.85 / 55.63 | 836 |
| 同配置，2 步 | 22.10 / 23.65 | 837 |

缓存前后在该 BF16 输入上逐值一致。BF16 + SDPA 十步与本地 FP32 十步对比，MAE 为 0.00494，最大绝对误差为 0.24757。实现依据 [LeRobot π0.5](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/pi05/modeling_pi05.py) 和 [PiGemma](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/pi_gemma.py) 独立编写，尚未与官方完整模型做端到端数值对齐。[原始记录](results/metrics.json)

**第二轮只改变执行方式。** 在同一 BF16 + 缓存 + SDPA 实现上交替计时，各 30 次，轮换 5 组输入。每组先核对普通执行和图回放的输出逐值相同。图回放包含把输入复制到固定缓冲区、回放和克隆输出。两步行使用首轮校正器，混合长度校正器未单独计时。

| 前缀 | 计算路径 | 常规 P50 / P95 (ms) | CUDA Graph P50 / P95 (ms) | P50 降幅 |
|---:|---|---:|---:|---:|
| 64 | 10 步 | 109.17 / 124.11 | **58.96 / 64.57** | 45.99% |
| 576 | 10 步 | 109.24 / 113.22 | **62.30 / 67.10** | 42.97% |
| 64 | 2 步 + 校正 | 22.18 / 23.41 | 11.10 / 12.66 | 49.97% |
| 576 | 2 步 + 校正 | 22.35 / 23.15 | 12.48 / 13.92 | 44.17% |

[64 token 计时](results/graph.json) · [576 token 计时](results/graph-576.json) · [配对代码](graph.py)。十步图的一次性捕获约 125–126 ms，未计入稳态延迟。两轮使用不同的计时设计，应在同一轮内比较。P95 受样本量和笔记本负载影响。

**发布前复跑。** 同机同种子完整重跑后，六组逐输入 MSE 文件与初次导出完全一致。十步图回放的 P50 在 [64 token](results/repeat/graph.json) 下为 106.49 → 57.12 ms，在 [576 token](results/repeat/graph-576.json) 下为 107.90 → 62.07 ms。首页和上表保留首轮数据。

## 残差蒸馏

**初始假设。** 同一噪声、同一 KV、同一组冻结参数下，两步和十步积分结果间存在可学习的偏差。让小网络逐位置读入初始噪声和两步结果，再预测校正量。推理仍然调用两次原动作专家。

1. [首轮](experiment.py)用 144 组输入训练 28,960 参数的 MLP，600 次更新，另留 48 组评估。两步 MSE 为 0.171388，加训练集平均偏差为 0.168798，加学习校正为 0.119360。46/48 组改善。五步的 0.051917 仍更低。
2. [分布变化测试](shift.py)冻结校正器并换噪声。64 token 的 MSE 降幅为 31.57%，576 token 仅为 0.26%，后者只有 21/48 组改善，MAE 由 0.14555 增至 0.15952。[完整结果](results/shift.json)
3. [追加消融](mixed.py)重新训练三组同构网络，统一为 65 维输入，未启用长度条件时末通道为零。三组共享初始化、批次序列、144 组训练样本与 600 次更新。混合组将其中 72 个短前缀换成相同噪声的长前缀。长度条件为 `(P - 320) / 256`。另用新种子在每个长度测试 48 组，320 未在训练中出现。

| 合成 KV 长度 | 两步原始 MSE | 仅短前缀训练 | 长短各半 | 长短各半 + 长度 | 末列相对原始降幅 |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.178404 | **0.125260** | 0.136703 | 0.133529 | 25.15% |
| 320 | 0.093052 | 0.078936 | 0.059938 | **0.059595** | 35.95% |
| 576 | 0.070041 | 0.072766 | 0.041295 | **0.038819** | 44.58% |

[分组结果](results/mixed/report.json)。576 token 下，仅调整训练样本覆盖就降低了 41.04% 的误差。额外加入长度条件后总降幅达到 44.58%。64 token 下短前缀专用模型仍更好。各轮测试输入独立，不能把不同轮次的绝对值直接相减。当前结论限于合成条件和单次训练种子。

## GPU 复现

本次复现硬件为 RTX 3060 Laptop 6 GB。参考环境为 Linux、Python 3.11、CUDA 版 PyTorch 2.11.0 和 NumPy 1.26.4。按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择与驱动兼容的 CUDA wheel。先阅读[模型页的使用条款](https://huggingface.co/lerobot/pi05_base)。脚本直接请求公开文件的指定字节范围，需支持 HTTP Range 的网络环境。默认缓存位于 `~/.cache/fr3-pi05-expert/22c30e5b`，下载约 1.72 GB，按本次记录的 [SHA-256 清单](part-sha256.json) 核验分段。仓库仅发布代码和测量数据。

```bash
cd experiments/pi05
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.cuda.get_device_name(0))'
python fetch_expert.py
d="runs/$(date +%Y%m%d-%H%M%S)"
python experiment.py "$d"
python graph.py "$d" 64
python shift.py "$d"
python graph.py "$d" 576
python mixed.py "$d/mixed"
python reduce_errors.py "$d" "$d/paired-mse.json"
python audit.py "$d"
```

按顺序运行，保留新的结果目录。首轮校正器的误差导出使用 CPU 回读，汇总校验允许浮点舍入差。每次计时会随供电和散热变化。真实条件下优先采集同一观测对应的有效前缀、噪声、教师及少步输出，再用独立回合验证轨迹偏差和夹爪切换。详见[从动作专家到 FR3](lecture.md#从动作专家到-fr3)。
