# 控制权切换与故障排查

[动作专家中文讲义](experiments/pi05/lecture.md) · [推理优化与蒸馏面试追问](experiments/pi05/interview.md)

## 模型还在推理时，Quest 如何接管？

机器人服务默认由遥操作持有控制权。模型申请限时租约后，每次请求都带上本次租约的 token。执行线程独立续期。遥操作发出控制请求时，服务切换控制归属并清除旧 token。即使推理线程稍后返回，旧租约下的命令也会被拒绝。

```mermaid
stateDiagram-v2
    [*] --> Teleop
    state "Quest 遥操作" as Teleop
    state "模型租约有效" as Model
    Teleop --> Model: claim_model
    Model --> Model: heartbeat
    Model --> Teleop: release_model
    Model --> Teleop: 检测到租约过期
    Model --> Teleop: Quest 抢占
    Teleop --> Teleop: 拒绝过期模型请求
```

**为什么同时检查 owner 和 token？** 模型 A 失去控制权后，模型 B 可以重新申请。此时 owner 又是 model，旧请求仍需靠 token 区分。状态检查和更新由同一把锁保护。

**心跳停止后什么时候失效？** 租约以单调时钟计算截止时间。下一次授权、查询或轮询会检查是否过期。过期通知可由 `poll_expired()` 消费一次。上层服务负责处理控制切换与后续动作。

## 三种容易混淆的现象

| 现场表现 | 查看哪些事件 | 如何判断 |
| --- | --- | --- |
| 动作间隔突然增大 | `action_tick`、`chunk_ready` | 对相邻分发时间戳求差，检查新块是否晚于队列耗尽 |
| 间隔规则却提前退出 | `inference_error`、`rollout_finished` | 对比可续接步数与预计延迟，如 6 步小于 11 步 |
| 人接管后模型退出 | `teleop_takeover`、服务返回 409 | 检查控制归属和租约是否已切换 |

`action_queue_underrun` 日志有一秒节流。多次漏发可能只记一条日志，首块到达前也可能记下空队列。计算连续性时使用相邻 `action_tick` 的单调时间戳，并独立统计退出原因。

## 如何验证

在[接管实验](experiments/rollout-case.md)里，内存机器人接受两条模型命令后模拟遥操作接管，第三条指令被拒绝，调度线程以 `teleop_takeover` 退出。原项目中的 `tests/test_control_lease.py` 另覆盖申请与续期、重复申请、抢占、过期通知四种情况。

[系统架构](architecture.md) · [RTC 可复算数据](experiments/README.md)
