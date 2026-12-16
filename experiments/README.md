# 24 Hz 动作调度实验

## 从时间戳复算

```bash
python3 experiments/analyze_rtc.py
```

```text
24 Hz | injected delay 450 ms | time limit 2.5 s
horizon  init_ms  median_max_gap_ms  reached_limit
     16       30              250.0  0/6
     16      450               41.8  0/6
     32       30              250.0  6/6
     32      450               42.0  6/6
```

[数据文件](data/rtc.json) 汇总 2026-12-16 的两批运行，每批每组 3 次。场景为 FR3 扩展的 `RolloutController`、假观测节点、固定延迟的策略客户端和内存机器人。使用主机单调时钟记录真实线程的分发事件。策略替身返回固定动作，控制周期为 1/24 秒，RTC 补队列余量为 4 步，运行时限为 2.5 秒。

- `ticks_ns` 以每次运行的首次分发为零点。对相邻时间戳作差，取每次运行的最大值，再取组内中位数。启动等待和最后一次分发后的时间不计入间隔。
- `chunks` 按返回顺序记录续接前可用步数、估计延迟步数、丢弃的前缀长度和新队列长度。
- `outcome` 为 `timeout` 表示调度器跑到实验时限。提前退出也计入间隔统计。这个计数衡量调度能否持续运行，任务成功率需另行评测。

## 为什么短间隔也会提前退出

**延迟估计决定什么时候开始补队列。** 450 ms 对应 `ceil(0.45 × 24) = 11` 步。初始估计 30 ms 只预留 1 步，加上 4 步余量，队列剩 5 步时就开始请求。首轮响应赶不上，分发出现空档。估计调到 450 ms 后，触发阈值升到 15 步。

**预测长度决定下一轮还能接多少步。** 看数据中 `horizon=16, initial_latency_ms=450, repeat=1` 的第二个动作块。推理返回时已前进 10 步，16 步中剩 6 步。下一轮预计需要 11 步，调度器报出 `available=6, delay=11` 并退出。退出前动作间隔依然接近一个周期。相同条件下，32 步配置首次续接后还剩 22 步，覆盖了下一次推理。

![首轮分发时间线](data/dispatch.svg)

这组对照固定了输入动作和注入延迟，反映的是给定时长内的调度行为。实机负载、网络抖动和预测质量会影响实际执行。

## 在 FR3 扩展工作区重新采集

使用已安装原项目依赖的 Python 环境。将第一行改为包含 `tests/test_pi05_rollout.py` 和 `real_world/model_deployment` 模块的项目根目录。实验入口只构造内存客户端。

```bash
rdp_source=/path/to/reactive_diffusion_policy
run_dir=$(mktemp -d)
python3 experiments/run_rtc_matrix.py "$rdp_source" "$run_dir/batch"
python3 experiments/analyze_rtc.py "$run_dir/batch/rtc.json"
```

一次命令采集一批 12 次运行。四组均使用同一调度器和测试替身，16 步配置的续接异常会记录在 JSONL 中。真实线程的时间测量随主机调度略有浮动。参见[原六组基线与接管实验](rollout-case.md)。

## 动作队列在什么情况下会耗尽？

在仓库根目录运行：

```bash
python3 experiments/queue_latency.py
python3 -m unittest discover -s experiments -p 'test_*.py' -v
```

实测输出：

```text
action_hz=24 queued_actions=5
delay_ms=30 missed_ticks=0 first_empty_ms=- max_gap_ms=41.7
delay_ms=450 missed_ticks=5 first_empty_ms=250.0 max_gap_ms=250.0
```

模型只模拟一次补队列。以请求发出的时刻为零点，动作循环每隔 1/24 秒取一项，旧队列起始有 5 项。响应会在到达后补充队列。响应与执行 tick 同时到达时，先补队列再分发动作。最大间隔从零点的上一次分发开始，统计到响应后的第一条分发为止。

30 ms 的响应在第一个执行周期到来前就准备好了。450 ms 场景中，第 5 个动作在约 208.3 ms 分发，第 6 到第 10 个 tick 无动作可发。第一条新动作约在 458.3 ms 分发，距离上一条 250.0 ms。另有两个边界测试验证，在 250 ms 准时到达的响应可赶上第 6 个 tick，晚 1 ms 就会错过。

运行使用确定性的逻辑时钟，无需 ROS2、OpenPI、机器人或网络。这个实验帮助解释异步推理与执行为什么需要预算剩余队列。它没有模拟 π0.5 输出、RTC 前缀匹配、网络抖动或机器人控制。
