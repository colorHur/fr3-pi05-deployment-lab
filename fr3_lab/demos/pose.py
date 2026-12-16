"""Check recorded labels against the deployment adapter without a robot."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from fr3_lab.action_adapter import DeltaActionIntegrator, tcp_tracking_error
from fr3_lab.pose_codec import (
    action_between_messages,
    state10_from_pose_gripper,
    state_from_message,
    terminal_hold_action,
)


@dataclass(frozen=True)
class Frame:
    leftRobotTCP: np.ndarray
    leftRobotGripperState: tuple[float, float]

    @property
    def tcp_wxyz(self):
        xyz, angles = self.leftRobotTCP[:3], self.leftRobotTCP[3:]
        xyzw = Rotation.from_euler("xyz", angles).as_quat()
        return np.r_[xyz, np.roll(xyzw, 1)]


def episodes():
    # Non-commuting rotations expose an incorrect multiplication order.
    # The discontinuity between episodes must never become an action.
    return [
        [
            Frame(np.r_[0.40, 0.10, 0.40, np.deg2rad([40, 0, 0])], (0.06, 0)),
            Frame(np.r_[0.405, 0.10, 0.40, np.deg2rad([40, 0, 2])], (0.04, 0)),
        ],
        [
            Frame(np.r_[0.32, 0.01, 0.30, np.deg2rad([0, 5, 0])], (0.02, 0)),
            Frame(np.r_[0.32, 0.01, 0.31, np.deg2rad([3, 5, 0])], (0.03, 0)),
        ],
    ]


def encode_episode(frames):
    """Keep one label per observation, including single-frame episodes."""
    if not frames:
        raise ValueError("empty episode")
    actions = [action_between_messages(a, b) for a, b in zip(frames, frames[1:])]
    return np.stack([*actions, terminal_hold_action(frames[-1])])


def evaluate(frames):
    states = np.stack([state_from_message(f) for f in frames])
    online = np.stack([
        state10_from_pose_gripper(f.tcp_wxyz, f.leftRobotGripperState[0])
        for f in frames
    ])
    actions = encode_episode(frames)
    commands = DeltaActionIntegrator().integrate_chunk(frames[0].tcp_wxyz, actions)
    errors = []
    for command, expected in zip(commands, [*frames[1:], frames[-1]], strict=True):
        pos, rot = tcp_tracking_error(command.target_tcp_wxyz, expected.tcp_wxyz)
        width = abs(command.gripper_width_m - expected.leftRobotGripperState[0])
        errors.append([pos, rot, width])
    return states, actions, np.max(np.abs(states - online)), np.max(errors, axis=0)


def wrong_order_error_deg(a, b):
    delta = action_between_messages(a, b)[3:6]
    start = Rotation.from_euler("xyz", a.leftRobotTCP[3:])
    goal = Rotation.from_euler("xyz", b.leftRobotTCP[3:])
    wrong = start * Rotation.from_rotvec(delta)
    return np.rad2deg((goal.inv() * wrong).magnitude())


def main():
    trajectories = episodes()
    for i, frames in enumerate(trajectories, 1):
        states, actions, state_error, errors = evaluate(frames)
        print(f"episode {i} | state[0] = {states[0].round(6)}")
        print(f"action[0] = {actions[0].round(6)} | hold = {actions[-1]}")
        print(f"max |state diff| = {state_error:.2e} | replay errors: "
              f"{errors[0]:.2e} m, {np.rad2deg(errors[1]):.2e} deg, "
              f"width {errors[2]:.2e} m")
    print(f"right-multiply counterexample: {wrong_order_error_deg(*trajectories[0]):.6f} deg")


if __name__ == "__main__":
    main()
