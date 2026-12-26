# Franka FR3 × π0.5 · 真机部署与实时动作调度

我在 Franka FR3 上跑通了从 Quest 示教采集到 π0.5 自主操作的闭环。部署中最棘手的问题是动作连续性。控制线程每 **41.7 ms** 就要发一次目标，策略服务一次推理却可能跨越多个控制周期。这个项目记录了我如何接入观测和动作、排查队列断流，并用调度日志验证补队列策略。

[π0.5 推理与蒸馏](experiments/pi05/README.md) · [三个离线实验](fr3_lab/README.md) · [系统架构](architecture.md) · [调度实验](experiments/README.md) · [遥操作映射](tutorial.md) · [控制权与接管](fr3_interview_handbook.md)

## Quest 3 遥操作示教

[![FR3 拉开抽屉、抓起红色物体并放入抽屉，点击查看遥操作视频](media/quest-teleop.jpg)](https://raw.githubusercontent.com/colorHur/fr3-pi05-deployment-lab/main/media/quest-teleop.mp4)

[▶ 播放示教短片](https://raw.githubusercontent.com/colorHur/fr3-pi05-deployment-lab/main/media/quest-teleop.mp4) · 36.5 秒 · 2 倍速 · 无声 · [下载 MP4](media/quest-teleop.mp4?raw=1)

这段录像展示我用 Quest 3 控制 FR3 完成一次抽屉收纳。**00:09** 开始对准物体，**00:17** 提起并调整姿态，**00:26** 将物体放入抽屉，**00:31** 推回抽屉。抓取后转向的过程适合对照[手柄到末端的位姿映射](tutorial.md)理解。

## 真机部署

```mermaid
flowchart LR
    Q[Quest 3] -->|示教与接管| L[控制权仲裁]
    L --> F[FR3 与夹爪]
    F -->|TCP 位姿与夹爪宽度| S[ROS 2 采样]
    C[外部与腕部 RGB] --> S
    S -->|示教| D[分块录制 → LeRobot v3]
    S -->|双 RGB + 10 维状态| P[OpenPI · π0.5]
    T[任务指令] --> P
    P -->|H × 7 动作块| A[RTC 续接与位姿积分]
    A -->|24 Hz| L
```

- **示教与数据**　将手柄相对位移映射到机械臂基坐标系，按 24 Hz 采样图像与机器人状态，分块保存轨迹，再离线转换为 LeRobot v3。
- **策略接入**　用末端位置、旋转矩阵前两列和夹爪宽度构造 10 维状态。将模型返回的平移、旋转增量和绝对夹爪宽度转换为机器人目标。
- **执行与接管**　推理线程生成下一段动作，执行线程按周期分发并维持控制权租约。Quest 接管后，机器人服务拒绝旧租约上的模型指令。

## π0.5 动作专家 · 6 GB 显存下的推理优化与蒸馏

执行线程关心下一块动作何时到达。为了分清耗时来自哪里，我把 π0.5 的动作专家单独取出，在 RTX 3060 Laptop 上测量相同输入的不同执行方式，再检验减少采样步数带来的误差。

| 问题 | 实测结果 | 证据 |
| --- | --- | --- |
| 保留 10 步，能省多少时间？ | 64 token 前缀下，CUDA Graph 将 P50 从 **109.17 降到 58.96 ms**。576 token 下为 109.24 → 62.30 ms。 | [逐次计时与验证](experiments/pi05/README.md#推理延迟) |
| 只采两步，能补回多少误差？ | 在 576 token 的新输入上，混合长度训练加长度条件将两步输出相对十步教师的 MSE 从 **0.070041 降到 0.038819**。短前缀专用模型在短输入上仍占优。 | [分布变化与消融](experiments/pi05/README.md#残差蒸馏) |

两项实验使用公开 π0.5 Base 动作专家权重和合成 KV 前缀。计时覆盖动作专家，误差在 50 × 32 内部动作空间计算。下方的 FR3 调度实验则使用 24 Hz、7 维动作和可控的延迟注入。

```bash
# Python 3.10+ 标准库即可复算延迟分位数、配对误差和改善次数
python3 experiments/pi05/audit.py
```

[实验全记录与 GPU 复现](experiments/pi05/README.md) · [中文讲义](experiments/pi05/lecture.md) · [面试追问](experiments/pi05/interview.md)

## 三个可独立运行的部署实验

用合成输入复现采集、策略接入和控制权切换中的边界情况。无需 ROS 2、GPU 或机械臂。[安装、复现命令与结果解读](fr3_lab/README.md)

| 问题 | 离线实验结果 | 核心代码 |
| --- | --- | --- |
| 24 Hz 录制能拿到多少独立帧？ | 18.75 Hz 触觉源在 10 秒内输出 240 次快照，其中 53 次复用前帧 | [时间戳采样器](fr3_lab/latest_message_sampler.py) |
| 数据集动作能否还原下一帧？ | 两段轨迹回放通过，第一段改用错误的右乘后偏差 1.368° | [状态与动作编码](fr3_lab/pose_codec.py) · [积分器](fr3_lab/action_adapter.py) |
| Quest 接管后旧指令是否有效？ | 抢占后旧令牌立即失效，重新申请也不会恢复旧令牌 | [控制权租约](fr3_lab/control_lease.py) |

```bash
python3 -m fr3_lab.demos.sampling
python3 -m fr3_lab.demos.lease
# 位姿实验需要 NumPy 和 SciPy，建议在虚拟环境内安装
python3 -m pip install -r fr3_lab/requirements.txt
python3 -m fr3_lab.demos.pose
python3 -m unittest discover -s fr3_lab/tests -v
```

## 450 ms 推理延迟下，怎样避免动作断流？

我在 FR3 的 RTC（Real-Time Chunking）调度器中注入固定延迟，分别改变预测长度和初始延迟估计。**固定 32 步时，把初始估计从 30 ms 调到 450 ms，最大分发间隔的中位数从 250.0 ms 降至 42.0 ms。** 每组 6 次，使用离线客户端，执行频率 24 Hz。

![同为 32 步预测，初始估计 30 ms 时两次分发之间出现 250 ms 空档，450 ms 时分发更加均匀](experiments/data/dispatch.svg)

每条竖线代表一次动作分发。图中展示每组第一次运行，下表汇总全部 24 次运行。

| 预测长度 | 初始延迟估计 | 最大分发间隔中位数 | 运行到 2.5 秒时限 |
| ---: | ---: | ---: | ---: |
| 16 步 | 30 ms | 250.0 ms | 0/6 |
| 16 步 | 450 ms | 41.8 ms | 0/6 |
| 32 步 | 30 ms | 250.0 ms | 6/6 |
| 32 步 | 450 ms | **42.0 ms** | **6/6** |

**为什么 41.8 ms 那组反而提前退出？** 提前补队列解决了第一处空档，但 16 步动作块扣掉已执行的前缀后，剩余动作仍然覆盖不了下一轮推理。定位这种故障需要同时看分发间隔和退出原因。[逐步还原日志](experiments/README.md#为什么短间隔也会提前退出)

## 本地复算 RTC 日志

克隆后在仓库根目录运行，只需 Python 3.10+ 标准库。

```bash
python3 experiments/analyze_rtc.py
python3 experiments/queue_latency.py
python3 -m unittest discover -s experiments -p 'test_*.py' -v
```

第一条命令读取[公开的相对时间戳与队列快照](experiments/data/rtc.json)，第二条用逻辑时钟复现 5 个周期的漏发。要重新注入延迟，可在配有 FR3 扩展的工作区运行[实验入口](experiments/run_rtc_matrix.py)。

采集与机器人系统基于 [Reactive Diffusion Policy](https://github.com/xiaoxiaoxh/reactive_diffusion_policy) 扩展，π0.5 推理由 OpenPI 提供。动作专家独立实验使用 [LeRobot π0.5 Base](https://huggingface.co/lerobot/pi05_base) 权重。
