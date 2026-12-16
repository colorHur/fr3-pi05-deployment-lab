"""Convert FR3 model delta chunks into bounded absolute Franka TCP targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ActionLimits:
    min_gripper_width_m: float = 0.0
    max_gripper_width_m: float = 0.080
    # Includes the measured official-start TCP (~x=0.31--0.33 m) as well as
    # the training q01/q99 region. These are initial software gates, not a
    # measured collision-free envelope.
    workspace_min_m: tuple[float, float, float] = (0.280, -0.080, 0.220)
    workspace_max_m: tuple[float, float, float] = (0.600, 0.330, 0.690)

    def __post_init__(self):
        low = np.asarray(self.workspace_min_m, dtype=np.float64)
        high = np.asarray(self.workspace_max_m, dtype=np.float64)
        if low.shape != (3,) or high.shape != (3,) or np.any(low >= high):
            raise ValueError("invalid workspace bounds")


@dataclass(frozen=True)
class AbsoluteCommand:
    target_tcp_wxyz: np.ndarray
    gripper_width_m: float
    raw_action: np.ndarray
    applied_action: np.ndarray
    translation_clipped: bool
    rotation_clipped: bool
    gripper_clipped: bool


class UnsafeActionError(ValueError):
    pass


def _normalize_quaternion_wxyz(quaternion: Iterable[float]) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError("quaternion must be finite wxyz[4]")
    norm = float(np.linalg.norm(value))
    if norm < 1e-8:
        raise ValueError("quaternion norm is zero")
    return value / norm


def _rotation_from_wxyz(quaternion: Iterable[float]) -> Rotation:
    value = _normalize_quaternion_wxyz(quaternion)
    return Rotation.from_quat([value[1], value[2], value[3], value[0]])


def _rotation_to_wxyz(rotation: Rotation) -> np.ndarray:
    quaternion_xyzw = rotation.as_quat()
    return np.asarray(
        [
            quaternion_xyzw[3],
            quaternion_xyzw[0],
            quaternion_xyzw[1],
            quaternion_xyzw[2],
        ],
        dtype=np.float64,
    )


def stitch_absolute_tcp_trajectory(
    anchor_tcp_wxyz: Iterable[float],
    target_tcp_wxyz: np.ndarray,
    *,
    blend_steps: int,
) -> np.ndarray:
    """Continuously join a new absolute TCP suffix to an old queued target.

    The first returned pose equals ``anchor_tcp_wxyz``.  A base-frame position
    correction and a left-multiplied SO(3) geodesic correction then decay with
    a cubic smoothstep, reaching the unmodified new trajectory at the final
    blended sample.  This changes only processed robot targets; the model-space
    actions used by RTC guidance remain untouched.
    """
    if (
        isinstance(blend_steps, bool)
        or not isinstance(blend_steps, int)
        or blend_steps < 2
    ):
        raise ValueError("blend_steps must be an integer >= 2")

    anchor = np.asarray(anchor_tcp_wxyz, dtype=np.float64)
    targets = np.asarray(target_tcp_wxyz, dtype=np.float64)
    if anchor.shape != (7,) or not np.isfinite(anchor).all():
        raise ValueError("anchor TCP must be finite [7]")
    if targets.ndim != 2 or targets.shape[1:] != (7,):
        raise ValueError("target TCP trajectory must have shape [K,7]")
    if not np.isfinite(targets).all():
        raise ValueError("target TCP trajectory must be finite")
    if len(targets) == 0:
        return targets.copy()

    anchor_rotation = _rotation_from_wxyz(anchor[3:])
    target_rotations = [_rotation_from_wxyz(pose[3:]) for pose in targets]
    result = targets.copy()
    for index, rotation in enumerate(target_rotations):
        result[index, 3:] = _rotation_to_wxyz(rotation)

    blend_count = min(blend_steps, len(result))
    position_correction = anchor[:3] - result[0, :3]
    rotation_correction = anchor_rotation * target_rotations[0].inv()
    rotation_correction_rotvec = rotation_correction.as_rotvec()

    for index in range(blend_count):
        if blend_count == 1:
            alpha = 1.0
        else:
            phase = index / (blend_count - 1)
            smoothstep = phase * phase * (3.0 - 2.0 * phase)
            alpha = 1.0 - smoothstep
        result[index, :3] += alpha * position_correction
        corrected_rotation = (
            Rotation.from_rotvec(alpha * rotation_correction_rotvec)
            * target_rotations[index]
        )
        result[index, 3:] = _rotation_to_wxyz(corrected_rotation)

    return result


class DeltaActionIntegrator:
    """Integrate base-frame model deltas using the training convention."""

    def __init__(
        self,
        limits: ActionLimits | None = None,
        *,
        enforce_workspace: bool = True,
    ):
        self.limits = limits or ActionLimits()
        self.enforce_workspace = bool(enforce_workspace)
        self._position: np.ndarray | None = None
        self._rotation: Rotation | None = None

    def reset(self, measured_tcp_wxyz: Iterable[float]) -> None:
        pose = np.asarray(measured_tcp_wxyz, dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("measured TCP must be finite [x,y,z,qw,qx,qy,qz]")
        quaternion = _normalize_quaternion_wxyz(pose[3:])
        self._position = pose[:3].copy()
        self._rotation = Rotation.from_quat(
            [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
        )

    def step(self, action: Iterable[float]) -> AbsoluteCommand:
        if self._position is None or self._rotation is None:
            raise RuntimeError("integrator must be reset from measured TCP first")
        raw = np.asarray(action, dtype=np.float64)
        if raw.shape != (7,) or not np.isfinite(raw).all():
            raise UnsafeActionError("action must be finite [7]")
        applied = raw.copy()

        translation = applied[:3]
        translation_clipped = False

        rotvec = applied[3:6]
        rotation_clipped = False

        width = float(applied[6])
        hard_width_margin = 0.01
        if not (
            self.limits.min_gripper_width_m - hard_width_margin
            <= width
            <= self.limits.max_gripper_width_m + hard_width_margin
        ):
            raise UnsafeActionError(f"gripper width {width:.6f}m is implausible")
        clipped_width = float(
            np.clip(
                width,
                self.limits.min_gripper_width_m,
                self.limits.max_gripper_width_m,
            )
        )
        gripper_clipped = clipped_width != width
        applied[6] = clipped_width

        target_position = self._position + translation
        if self.enforce_workspace:
            workspace_min = np.asarray(self.limits.workspace_min_m)
            workspace_max = np.asarray(self.limits.workspace_max_m)
            if np.any(target_position < workspace_min) or np.any(
                target_position > workspace_max
            ):
                raise UnsafeActionError(
                    "absolute TCP target outside configured workspace: "
                    f"{target_position.tolist()}"
                )

        # Training and RT both use spatial/base-frame left multiplication.
        target_rotation = Rotation.from_rotvec(rotvec) * self._rotation
        quaternion_xyzw = target_rotation.as_quat()
        quaternion_wxyz = np.asarray(
            [
                quaternion_xyzw[3],
                quaternion_xyzw[0],
                quaternion_xyzw[1],
                quaternion_xyzw[2],
            ],
            dtype=np.float64,
        )
        self._position = target_position
        self._rotation = target_rotation
        return AbsoluteCommand(
            target_tcp_wxyz=np.concatenate([target_position, quaternion_wxyz]),
            gripper_width_m=clipped_width,
            raw_action=raw.copy(),
            applied_action=applied.copy(),
            translation_clipped=translation_clipped,
            rotation_clipped=rotation_clipped,
            gripper_clipped=gripper_clipped,
        )

    def integrate_chunk(
        self,
        measured_tcp_wxyz: Iterable[float],
        actions: np.ndarray,
    ) -> list[AbsoluteCommand]:
        values = np.asarray(actions, dtype=np.float64)
        if values.ndim != 2 or values.shape[1:] != (7,):
            raise ValueError("actions must have shape [K,7]")
        self.reset(measured_tcp_wxyz)
        return [self.step(action) for action in values]


def stale_action_steps(
    observation_monotonic_ns: int,
    receive_monotonic_ns: int,
    *,
    action_fps: float = 24.0,
) -> int:
    if action_fps <= 0:
        raise ValueError("action_fps must be positive")
    elapsed_ns = max(0, int(receive_monotonic_ns) - int(observation_monotonic_ns))
    return int(np.ceil(elapsed_ns * action_fps / 1e9))


def tcp_tracking_error(
    target_tcp_wxyz: Iterable[float],
    measured_tcp_wxyz: Iterable[float],
) -> tuple[float, float]:
    """Return base-frame position norm and SO(3) geodesic error."""
    target = np.asarray(target_tcp_wxyz, dtype=np.float64)
    measured = np.asarray(measured_tcp_wxyz, dtype=np.float64)
    if (
        target.shape != (7,)
        or measured.shape != (7,)
        or not np.isfinite(target).all()
        or not np.isfinite(measured).all()
    ):
        raise ValueError("target and measured TCP must be finite [7]")
    target_q = _normalize_quaternion_wxyz(target[3:])
    measured_q = _normalize_quaternion_wxyz(measured[3:])
    target_rotation = Rotation.from_quat(
        [target_q[1], target_q[2], target_q[3], target_q[0]]
    )
    measured_rotation = Rotation.from_quat(
        [measured_q[1], measured_q[2], measured_q[3], measured_q[0]]
    )
    return (
        float(np.linalg.norm(target[:3] - measured[:3])),
        float((target_rotation * measured_rotation.inv()).magnitude()),
    )
