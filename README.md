# Franka FR3 × π0.5｜真机部署、多模态动作蒸馏与实时调度

我在 Franka FR3 上跑通了从 Quest 3 示教、ROS 2 采集、LeRobot v3 转换到 π0.5 自主执行的链路。部署时，控制线程每 **41.67 ms** 要一个新目标。我从两个方向处理推理延迟，一是减少动作专家的采样步数，二是让异步队列在推理期间持续供给动作。

[真机示教视频](https://raw.githubusercontent.com/colorHur/fr3-pi05-deployment-lab/main/media/quest-teleop.mp4) · [系统架构](architecture.md) · [跨视频蒸馏与十种子复核](experiments/pi05/response_transfer/README.md) · [蒸馏与推理实验](experiments/pi05/visual_trajectory/README.md) · [轨迹压缩](experiments/pi05/visual_trajectory/TRAJECTORY.md) · [RTC 调度日志](experiments/README.md)

| 工程问题 | 实测结果 | 查看证据 |
|---|---|---|
| 在 LIBERO 微调新指令后，其他任务还能做吗？ | 三个本轮未训练任务，原基线 **45/45**，仅动作专家 **132/135**，再加 VLM 末层 **134/135**。两次差异来自同一个抽屉起点 | [LoRA 闭环与保留能力](experiments/pi05/libero/README.md) · [失败回放](experiments/pi05/libero/NOTES.md) |
| 计入双视角前缀，整次推理能快多少？ | LIBERO 十步采样，增加常驻层、双缓冲预取和动作图重放，单请求 P50 **775.66 → 507.23 ms**，36 对动作逐位相同 | [优化实现](experiments/pi05/libero/runtime/deploy.py) · [分阶段计时](experiments/pi05/libero/evidence/latency.json) |
| 换一段视频，视觉差分还有效吗？ | 两段实拍互换训练与测试，视觉差分相对逐点蒸馏的动作 MSE 分别降低 **7.46%** 和 **3.47%** | [十种子结果](experiments/pi05/response_transfer/outputs/stability.json) · [差分实现](experiments/pi05/response_transfer/distill.py) |
| 两步采样能保留多少教师信息？ | 相对原生两步，蒸馏后对十步教师的 MSE 降低 **75.8%**，48 个留出画面均改善 | [训练代码](experiments/pi05/visual_trajectory/visual.py) · [逐帧误差](experiments/pi05/visual_trajectory/results/frame_mse.json) |
| 动作采样能快多少？ | 同为 CUDA Graph，十步到蒸馏两步的 P50 从 **64.39 降至 12.50 ms**，加速 **5.15×** | [计时代码](experiments/pi05/visual_trajectory/replay.py) · [逐次计时](experiments/pi05/visual_trajectory/results/replay.json) |
| 16 步动作块能压缩到多小？ | 186 个真实验证窗口，载荷 **448 → 112 B**，相对原预测的位置重建 RMSE **0.091 mm** | [编码器](experiments/pi05/visual_trajectory/codec.py) · [18 组对照](experiments/pi05/visual_trajectory/results/codec.json) |
| 推理延迟达到 450 ms 时如何避免断流？ | 32 步动作块下调整预取时机，离线最大分发间隔中位数 **250 → 42 ms** | [RTC 源码入口](experiments/run_rtc_matrix.py) · [24 次记录](experiments/data/rtc.json) |

在仓库根目录运行以下命令即可复算主要指标。只需 Python 3.10+ 标准库。

```bash
python3 experiments/pi05/libero/review.py
python3 experiments/pi05/response_transfer/audit.py
python3 experiments/pi05/visual_trajectory/audit_results.py
python3 experiments/analyze_rtc.py
```

LIBERO 结果来自单独的仿真任务权重，推理计时从 CPU 收到双视角图像到 CPU 收到动作。下文 **5.15×** 只覆盖另一组实验中前缀已就绪后的采样阶段。两组都不能作为 FR3 实机闭环成功率或整机加速比。[对照设计、合并误差与复现方法](experiments/pi05/libero/README.md)

## Quest 3 遥操作示教

[![FR3 拉开抽屉、抓起红色物体并放入抽屉，点击查看遥操作视频](media/quest-teleop.jpg)](https://raw.githubusercontent.com/colorHur/fr3-pi05-deployment-lab/main/media/quest-teleop.mp4)

[▶ 播放示教短片](https://raw.githubusercontent.com/colorHur/fr3-pi05-deployment-lab/main/media/quest-teleop.mp4) · 36.5 秒 · 2 倍速 · 无声 · [下载 MP4](media/quest-teleop.mp4?raw=1)

这段录像展示我用 Quest 3 控制 FR3 完成一次抽屉收纳。**00:09** 开始对准物体，**00:17** 提起并调整姿态，**00:26** 将物体放入抽屉，**00:31** 推回抽屉。抓取后转向的过程适合对照[手柄到末端的位姿映射](tutorial.md)理解。

## 换一段视频，两步学生还能跟上教师吗？

在两段实拍视频上交换训练与测试角色。每次只用源视频中段的 8 帧拟合两个读出头，目标视频整段留出。固定公开 π0.5 基座、单目画面、占位状态和配对噪声，比较三种两步学生。各方法使用相同的六种图文条件，动作误差以十步教师输出的 50 × 32 内部动作块为参照。

| 训练 → 测试 | 逐点蒸馏 MSE | 加视觉差分 | 加视觉、语言与交互差分 |
|---|---:|---:|---:|
| Quest → Pen | 0.0008967 | **0.0008298**（↓ 7.46%） | 0.0008346（↓ 6.92%） |
| Pen → Quest | 0.0005375 | **0.0005189**（↓ 3.47%） | 0.0005287（↓ 1.64%） |

先对十个训练种子的误差取均值，再与逐点蒸馏相比。视觉差分在两个方向分别有 10/10、9/10 个种子改善。联合损失对开关指令的响应更接近教师，但在留出的仿真视频上，初始三个种子的联合版虽然降低了动作 MSE，语言响应误差却分别上升了 1.31% 和 7.44%。这些离线结果无法直接推断闭环任务成功率。

[实验报告与消融](experiments/pi05/response_transfer/README.md) · [训练目标与复现](experiments/pi05/response_transfer/method.md) · [动作窗口加权](experiments/pi05/response_transfer/WINDOWS.md) · [从注意力到动作专家](experiments/pi05/response_transfer/study/讲义.md)

## 从十步教师到两步学生

下面的实验比较蒸馏与原生采样，使用两段视频内的时间划分。这里的 **75.8%** 以原生两步为基线，与上面跨视频实验的百分比不能相加。

![三种动作采样方案的 P95、控制周期预算与教师误差](experiments/pi05/visual_trajectory/results/latency.svg)

我从两段真机视频抽取 96 帧，按时间划分训练和验证，用公开 π0.5 Base 分层提取视觉语言 KV。冻结动作专家，为两个积分区间各拟合一个速度读出头。第二段用学生实际到达的中点训练。为检查学生是否跟随画面改变动作，我固定噪声、替换图像，把两帧的动作差也加入监督。

| 方案 | 对十步教师的 MSE ↓ | 换帧响应相对误差 ↓ |
|---|---:|---:|
| 原生两步 | 0.001649 | 0.584 |
| 两步 · 学生中点监督 | 0.000415 | 0.504 |
| 两步 · 加入同噪声差分 | **0.000399** | **0.491** |
| 原生五步 | 0.000153 | 0.185 |

**怎么选？** 三组种子下，差分监督比学生中点版再降 3.76% MSE。五步更接近教师，但其图重放 P95 已占 34.60 ms。两步 P95 为 13.94 ms，给其他环节留出更多时间。计时从 KV 在显存中就绪开始，单目视频与占位状态用于离线对照。完整闭环还需计入视觉、通信和执行。

[训练推导与消融](experiments/pi05/visual_trajectory/VISUAL.md) · [复现环境](experiments/pi05/visual_trajectory/REPRODUCE.md) · [早期合成 KV 实验](experiments/pi05/heads.md) · [面试追问](experiments/pi05/interview.md)

## 轨迹误差与动作压缩

在[公开的 186 个 FR3 验证窗口](https://github.com/wtzizi/pi05-franka-deployment/blob/6be4c96694d914137ef83b00c627e2452aef055b/evaluation/data/openloop.npz)中，原预测相对采集参考的位置误差超过 10 mm 的窗口从第 8 步的 26 个增加到第 16 步的 80 个。为观察压缩对轨迹的额外影响，我用 180 段仿真演示训练时间编码器，冻结后才评估这些真实窗口。

编码器固定直流分量保留平移终点，训练时累计位移并按左乘复合 SO(3) 旋转。每轴保留 4 个 FP16 系数，夹爪的 16 个 FP32 值原样传输。载荷缩小至 1/4，位置重建 RMSE 为 **0.09074 mm**，旋转为 **0.30945 mrad**。同样字节数下，固定 DCT 的旋转误差更低。这里比较的是解码轨迹与压缩前的预测，两段视频和这批窗口没有逐帧配对。

[轨迹实验与压力测试](experiments/pi05/visual_trajectory/TRAJECTORY.md) · [SO(3) 训练实现](experiments/pi05/visual_trajectory/trajectory.py) · [开环误差与夹爪事件](experiments/openloop/README.md)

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

## 进一步复现

克隆后在仓库根目录运行，只需 Python 3.10+ 标准库。

```bash
python3 experiments/pi05/summarize_heads.py
python3 experiments/queue_latency.py
python3 -m unittest discover -s experiments -p 'test_*.py' -v
```

第一条命令复算早期合成 KV 蒸馏实验，第二条用逻辑时钟复现 5 个周期的漏发。要重新注入延迟，可在配有 FR3 扩展的工作区运行[实验入口](experiments/run_rtc_matrix.py)。

[遥操作映射](tutorial.md) · [控制权与接管](fr3_interview_handbook.md) · [动作专家技术讲义](experiments/pi05/lecture.md)

采集与机器人系统基于 [Reactive Diffusion Policy](https://github.com/xiaoxiaoxh/reactive_diffusion_policy) 扩展，π0.5 推理由 OpenPI 提供。动作专家独立实验使用 [LeRobot π0.5 Base](https://huggingface.co/lerobot/pi05_base) 权重。
