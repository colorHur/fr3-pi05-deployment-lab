# FR3 部署架构

## 从示教到执行

Quest 端发送手柄位姿和按键。进入跟踪时保存手柄、机器人 TCP 各自的起点，再将手柄相对运动转换为机器人目标。采集时，外部相机、腕部相机和机器人状态分别发布 ROS 2 消息。录制器按 24 Hz 采样，分块写入轨迹。LeRobot v3 转换在录制结束后运行，视频编码耗时由离线流程承担。

| 环节 | 输入与输出 | 关键约束 |
| --- | --- | --- |
| 遥操作 | 60 Hz 读取 Quest，24 Hz 更新末端目标 | 重新开始跟踪时重置两个参考起点 |
| 多源采样 | 带时间戳的图像、TCP 与夹爪消息 → 观测快照 | TCP 和夹爪来自同一发布周期；图像记录来源时间和是否重复 |
| 数据转换 | 相邻测量位姿 → 7 维动作标签 | 最后一帧保持夹爪宽度，位姿增量归零，避免跨轨迹求差 |
| 策略推理 | 外部 RGB、腕部 RGB、10 维状态、文本 → H × 7 | 检查观测时效、双相机时间差与模型预测长度 |
| 动作执行 | 增量动作 → 绝对 TCP 目标与夹爪宽度 | 按 24 Hz 分发，执行线程同时维护租约 |

## 训练数据与在线观测如何对齐

| 向量 | 布局 | 坐标与单位 |
| --- | --- | --- |
| 状态 10 维 | 位置 3 + 旋转矩阵前两列 6 + 夹爪宽度 1 | 基坐标系，位置与宽度用米 |
| 动作 7 维 | 平移增量 3 + 旋转向量 3 + 目标宽度 1 | 平移用米，旋转用弧度，宽度为绝对值 |

离线标签取 `ΔR = R_next · R_current⁻¹`。部署侧将旋转向量还原为旋转矩阵，再用 `R_target = ΔR · R_current` 左乘。两个旋转一般不可交换，因此测试要使用非单位初始姿态。机器人接口四元数顺序是 `wxyz`，转换到 SciPy 时使用 `xyzw`。

例如 TCP 从 0.300 m 沿 x 方向移动到 0.301 m，夹爪从 0.080 m 收到 0.079 m，朝向保持不变。动作就是 `[0.001, 0, 0, 0, 0, 0, 0.079]`。逐帧还原下一位姿可以同时检查单位、旋转乘法顺序和夹爪语义。

## 推理与控制如何并行

普通异步模式按观测年龄跳过过时动作，从最新测得的 TCP 积分。RTC 模式从观测时刻对齐已执行历史和队列中的旧动作，将可用前缀与预计延迟发给策略服务。响应返回后，先按观测位姿积分整段动作，再丢弃已经执行的前缀，并对拼接处进行位姿过渡。

执行线程每个周期从队列取一条目标。推理返回得慢时，先检查队列是否耗尽，再检查剩余可续接步数。两类故障可以同时出现。[调度对照与时间线](experiments/README.md) · [租约与人工接管](fr3_interview_handbook.md)

原版 RDP 使用触觉条件解码潜在动作。FR3 的采集配置可选双 GelSight，当前 π0.5 在线策略采用双 RGB、状态和文本。

## 原项目源码地图

以下路径相对于带 FR3 扩展的源代码根目录。

| 模块 | 入口 |
| --- | --- |
| 怎样启动示教采集 | `tools/start_teleop_collection.sh` |
| 怎样记录数据 | `reactive_diffusion_policy/real_world/teleoperation/data_recorder.py` |
| 怎样转换为 LeRobot 数据 | `tools/convert_chunked_pkl_to_lerobot_v3.py` |
| 怎样启动模型部署 | `tools/run_pi05_fr3.py` |
| 模型观测如何整理 | `reactive_diffusion_policy/real_world/model_deployment/observation_node.py`、`observation.py` |
| 怎样调用模型服务 | `reactive_diffusion_policy/real_world/model_deployment/policy_client.py` |
| 动作如何安排和转换 | `reactive_diffusion_policy/real_world/model_deployment/rollout.py`、`action_adapter.py` |
| 如何与机器人服务通信 | `reactive_diffusion_policy/real_world/model_deployment/robot_client.py` |
| 模型与人如何交接控制权 | `reactive_diffusion_policy/real_world/robot/control_lease.py` |
