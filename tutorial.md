# Quest 遥操作与末端目标映射

操作员握住手柄开始跟踪时，手柄和 TCP 处于各自的初始位置。把当前手柄位置换算到机器人基坐标系，减去本次跟踪的手柄起点，再将缩放后的位移叠加到机器人起点。这样重新握住手柄时，第一帧的目标位置与当前机器人位置一致。

## 运行一个最小算例

```bash
python3 - <<'PY'
robot_start_x = 0.30
hand_start_x = 0.50
hand_now_x = 0.54
scale = 0.5
target_x = robot_start_x + scale * (hand_now_x - hand_start_x)
print(f"target_x = {target_x:.3f} m")
PY
```

手柄沿 x 轴移动了 4 cm，缩放后 TCP 目标移动 2 cm，输出为 `target_x = 0.320 m`。算例使用 0.5 便于手算。FR3 采集配置中的 `relative_translation_scale` 为 0.7，同样的位移在该配置下对应 2.8 cm。

## 在原项目中追踪请求

以左臂跟踪为例，在 FR3 扩展根目录检查以下入口。

```bash
src=reactive_diffusion_policy/real_world/teleoperation/teleop_server.py
rg -n 'unity2robot_frame|set_start_tcp|calc_relative_target|send_left_arm_waypoint' "$src"
```


| 搜索结果 | 这一步的数据 |
| --- | --- |
| `post('/unity')` | 接收 Quest/Unity 位姿消息，把消息放进缓冲区 |
| `unity2robot_frame` | 把手柄位姿换到机器人基座坐标系 |
| `set_start_tcp(left_tcp, ...)` | 开始跟踪时，记住机器人末端的实测位姿和已转换的手柄位姿 |
| `calc_relative_target(l_pos_from_unity, ...)` | 用当前手柄位姿和两个参考起点计算末端目标 |
| `send_left_arm_waypoint(left_target)` | 把算好的目标交给发送函数，后者向机器人服务提交请求 |

## 排查位置异常

- 刚开始跟踪时发生跳变，先检查两个起点是否在同一次跟踪开始时记录，以及手柄起点与当前位姿是否已转换到相同坐标系。
- 平移方向正确但距离不对，核查米与毫米、平移比例及限幅设置。
- 目标位置正确但机器人没有跟随，分别查看服务请求是否被授权、目标是否被接收、测量位姿是否变化。[控制权仲裁](fr3_interview_handbook.md)

[返回系统架构](architecture.md)
