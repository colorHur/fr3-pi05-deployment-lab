"""FR3 dataset labels (Euler xyz) and live observations (quaternion wxyz).

Messages need leftRobotTCP = [x, y, z, roll, pitch, yaw] in m/rad and
leftRobotGripperState = [width_m, auxiliary]. Only width is used.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from scipy.spatial.transform import Rotation


def _as_float_vector(message: Any, attribute: str, size: int) -> np.ndarray:
    value = np.asarray(getattr(message, attribute), dtype=np.float32)
    if value.shape != (size,):
        raise ValueError(f"{attribute} must have shape ({size},), got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{attribute} contains non-finite values")
    return value


def state_from_message(message: Any) -> np.ndarray:
    tcp_pose = _as_float_vector(message, "leftRobotTCP", 6)
    gripper = _as_float_vector(message, "leftRobotGripperState", 2)
    rotation = Rotation.from_euler("xyz", tcp_pose[3:]).as_matrix()
    rotation_6d = rotation[:, :2].T.reshape(-1)
    return np.concatenate(
        [tcp_pose[:3], rotation_6d, [gripper[0]]]
    ).astype(np.float32)


def action_between_messages(current: Any, following: Any) -> np.ndarray:
    """Return one controller-compatible Cartesian delta action.

    Translation and rotation are expressed in the robot base frame. Rotation
    uses the same target * current.inv() convention and rotvec/radian units as
    the OSC_POSE servo. The gripper component remains an absolute width target.
    This representation is also used during a joint-controller reset: its TCP
    feedback trajectory is converted to the same Cartesian action space, so an
    episode never changes action dimension or semantics mid-trajectory.
    """

    current_tcp = _as_float_vector(current, "leftRobotTCP", 6)
    following_tcp = _as_float_vector(following, "leftRobotTCP", 6)
    following_gripper = _as_float_vector(
        following, "leftRobotGripperState", 2
    )
    current_rotation = Rotation.from_euler("xyz", current_tcp[3:])
    following_rotation = Rotation.from_euler("xyz", following_tcp[3:])
    delta_rotation = following_rotation * current_rotation.inv()
    return np.concatenate(
        [
            following_tcp[:3] - current_tcp[:3],
            delta_rotation.as_rotvec(),
            [following_gripper[0]],
        ]
    ).astype(np.float32)


def terminal_hold_action(message: Any) -> np.ndarray:
    """Represent the terminal frame as zero Cartesian motion plus width hold."""

    gripper = _as_float_vector(message, "leftRobotGripperState", 2)
    action = np.zeros(7, dtype=np.float32)
    action[-1] = gripper[0]
    return action


def state10_from_pose_gripper(
    tcp_wxyz: Iterable[float],
    gripper_width_m: float,
) -> np.ndarray:
    """Build ``[xyz, R[:,0], R[:,1], width]`` exactly as training did."""
    pose = np.asarray(tcp_wxyz, dtype=np.float64)
    width = float(gripper_width_m)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("TCP pose must be finite [x,y,z,qw,qx,qy,qz]")
    if not np.isfinite(width):
        raise ValueError("gripper width must be finite")
    quat_wxyz = pose[3:]
    norm = float(np.linalg.norm(quat_wxyz))
    if norm < 1e-8:
        raise ValueError("TCP quaternion is zero")
    quat_wxyz = quat_wxyz / norm
    rotation = Rotation.from_quat(
        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    ).as_matrix()
    return np.concatenate(
        [pose[:3], rotation[:, 0], rotation[:, 1], [width]]
    ).astype(np.float32)
