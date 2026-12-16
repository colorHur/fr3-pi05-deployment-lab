# FR3 部署接口的三个离线实验

把实机系统拆成三个可以单独排查的问题。采集端检查「这一帧能不能用」，策略端检查「这个动作会走到哪里」，执行端检查「谁有权下发指令」。输入来自合成轨迹和虚拟时钟，不连接机器人。

## 快速开始

在仓库根目录使用 Python 3.10+。采样与控制权实验只用标准库，可以先运行这两条命令。

```bash
python3 -m fr3_lab.demos.sampling
python3 -m fr3_lab.demos.lease
```

位姿转换和全部 30 个模块测试需要 NumPy 与 SciPy。以下命令适用于 Linux 和 macOS。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r fr3_lab/requirements.txt
python -m fr3_lab.demos.pose
python -m unittest discover -s fr3_lab/tests -v
```

另有 [RTC 分发日志与队列模拟](../experiments/README.md)，用 `python -m unittest discover -s experiments -v` 运行其 7 个测试。

## 1. 多传感器采样

[采样器](latest_message_sampler.py) · [实验入口](demos/sampling.py) · [测试](tests/test_latest_message_sampler.py)

```bash
python3 -m fr3_lab.demos.sampling
python3 -m fr3_lab.demos.sampling --source-hz 24
python3 -m fr3_lab.demos.sampling --max-age-ms 30
```

固定 24 Hz 采样 10 秒，TCP 每个周期更新，触觉源按指定频率生成消息。两路从 0 开始，周期四舍五入到整数纳秒。每个采样时刻只读取已到达的消息。重复率的分母为成功输出的快照数。

| 触觉源 | 最大帧龄 | 输出快照 | 不同触觉帧 | 重复帧 | 因过期拒绝 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 18.75 Hz | 100 ms | 240 | 187 | 53 (22.08%) | 0 |
| 24 Hz | 100 ms | 240 | 240 | 0 | 0 |
| 18.75 Hz | 30 ms | 134 | 134 | 0 | 106 |

**为什么重复率降到零还可能更糟？** 收紧帧龄阈值后，输出只覆盖 134/240 个采样时刻。检查数据质量时要同时看重复率、有效覆盖率和帧龄。用源消息序号识别重复，静止场景的连续独立帧也可能内容相同。

每次运行还会做一次独立的配对实验。让 GelSight 图像和 marker 的时间戳相差 1 ns，使用固定 60 ms 帧龄上限。

| 采样时刻 | 缓存情况 | 结果 |
| ---: | --- | --- |
| 55 ms | 第二帧的两个时间戳错开 | 回退到 0 ms 的完整配对 |
| 65 ms | 上一对已超过帧龄上限 | 拒绝快照，返回过期原因 |
| 70 ms | 迟到的 marker 携带正确的 50 ms 时间戳 | 恢复第二帧配对 |

严格匹配用于来自同一帧的信号。独立相机与 TCP 可按各自的采样时间读取，避免要求所有传感器共用同一个时间戳。

## 2. 从数据集标签还原下一帧

[状态与动作编码](pose_codec.py) · [动作适配器](action_adapter.py) · [实验入口](demos/pose.py) · [测试](tests/test_experiments.py)

```bash
python -m fr3_lab.demos.pose
```

同一 TCP 位姿在录制消息中使用 xyz 欧拉角，在部署端使用 wxyz 四元数。实验构造两段各含两帧的轨迹，分别经过两条编码路径，再将相邻帧生成的动作交给部署适配器积分。

| 数据 | 约定 |
| --- | --- |
| 10 维状态 | 位置 3 维，旋转矩阵第 1 列与第 2 列各 3 维，当前夹爪宽度 1 维 |
| 7 维动作 | 基坐标系平移增量 3 维（m），旋转向量 3 维（rad），下一帧绝对夹爪宽度 1 维（m） |
| 末帧 | 平移和旋转增量均为零，维持当前宽度，不与下一个 episode 的首帧做差 |

第一段从绕 X 轴旋转 40° 的姿态开始，在基坐标系沿 X 移动 5 mm，绕 Z 转 2°，夹爪从 60 mm 收到 40 mm。动作的最后一维为 `0.04`，若填入宽度变化量 `-0.02` 就会改变控制语义。

```text
action[0] = [0.005  0  0  0  0  0.034907  0.04]
hold      = [0      0  0  0  0  0         0.04]
```

训练标签按 `ΔR = R_next @ R_current.T` 构造，因此部署端用 `R_next = ΔR @ R_current` 还原。换成右乘会把增量解释到当前末端坐标系。第一段故意选用绕不同轴的旋转，错误右乘造成 **1.368019°** 的姿态偏差。若初始姿态是单位旋转，左右乘结果相同，测试就发现不了错误。

两段轨迹的在线与离线状态最大分量差均小于 1e-6，积分回放的位置、姿态和宽度误差分别小于 1e-6 m、1e-6 rad 和 1e-6 m。这些是数值转换误差，实机跟踪精度还取决于控制器和硬件。

## 3. 心跳、遥操作抢占与租约超时

[控制权实现](control_lease.py) · [实验入口](demos/lease.py) · [测试](tests/test_control_lease.py)

```bash
python3 -m fr3_lab.demos.lease
```

租约默认使用单调时钟。实验注入虚拟时钟，直接推进到指定时刻，避免依赖线程调度和真实等待。

| 时刻 | 事件 | 可观察结果 |
| ---: | --- | --- |
| 0 ms | 模型申请 250 ms 租约 | 模型获得令牌 |
| 125 ms | 携带令牌续期 | 到期时间延至 375 ms |
| 250 ms | 在原到期时刻发指令 | 仍获授权，剩余 125 ms |
| 300 ms | Quest 接管 | 旧令牌立即失效 |
| 500 ms | 模型重新申请 | 新令牌有效，旧令牌仍被拒绝 |
| 750 ms | 到期前未续期 | 回到遥操作，连续两次轮询超时事件依次返回 True、False |

**如何区分两种失去控制权的原因？** 抢占由 `authorize("teleop", None)` 的第二个返回值报告。超时在下一次调用租约接口时检查，`poll_expired()` 读取并清除待处理的超时事件。锁保护所有权、令牌和截止时间的联合更新。这里验证的是授权决策，执行器停止和队列清理由上层服务负责。

## 代码来源

从 FR3 工程的 `latest_message_sampler.py` 和 `action_adapter.py` 保留采样与积分实现。将 `lerobot_v3_conversion.py` 的标签函数和 `observation.py` 的状态编码提取到 `pose_codec.py`，去掉相机解码、ROS 消息和数据集写入依赖。控制权模块增加可注入的时钟。测试包含原工程的 22 个用例及 8 个跨模块回归用例。

[上游项目与许可说明](NOTICE) · [返回项目首页](../README.md)
