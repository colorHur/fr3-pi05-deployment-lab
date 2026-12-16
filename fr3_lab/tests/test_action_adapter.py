import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from fr3_lab.action_adapter import (
    ActionLimits,
    DeltaActionIntegrator,
    UnsafeActionError,
    stale_action_steps,
    stitch_absolute_tcp_trajectory,
    tcp_tracking_error,
)


class DeltaActionIntegratorTest(unittest.TestCase):
    def setUp(self):
        self.integrator = DeltaActionIntegrator()
        self.initial = np.array([0.4, 0.1, 0.4, 1.0, 0.0, 0.0, 0.0])
        self.integrator.reset(self.initial)

    def test_integrates_base_frame_translation(self):
        result = self.integrator.step([0.005, 0.0, 0.0, 0, 0, 0, 0.04])
        np.testing.assert_allclose(result.target_tcp_wxyz[:3], [0.405, 0.1, 0.4])
        np.testing.assert_allclose(result.target_tcp_wxyz[3:], [1, 0, 0, 0])

    def test_rotation_is_left_multiplied_and_output_is_wxyz(self):
        initial_rotation = Rotation.from_euler("x", 40, degrees=True)
        q_xyzw = initial_rotation.as_quat()
        self.integrator.reset(
            [0.4, 0.1, 0.4, q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
        )
        delta = Rotation.from_euler("z", 2, degrees=True).as_rotvec()
        result = self.integrator.step([0, 0, 0, *delta, 0.04])
        actual = Rotation.from_quat(
            [
                result.target_tcp_wxyz[4],
                result.target_tcp_wxyz[5],
                result.target_tcp_wxyz[6],
                result.target_tcp_wxyz[3],
            ]
        )
        expected = Rotation.from_rotvec(delta) * initial_rotation
        np.testing.assert_allclose(actual.as_matrix(), expected.as_matrix(), atol=1e-10)

    def test_translation_and_rotation_steps_are_not_limited(self):
        rotation = Rotation.from_euler("z", 20, degrees=True).as_rotvec()
        result = self.integrator.step([0.061, 0, 0, *rotation, 0.04])
        self.assertFalse(result.translation_clipped)
        self.assertFalse(result.rotation_clipped)
        self.assertAlmostEqual(result.applied_action[0], 0.061)
        np.testing.assert_allclose(result.applied_action[3:6], rotation)
        np.testing.assert_allclose(result.target_tcp_wxyz[:3], [0.461, 0.1, 0.4])

    def test_workspace_rejects(self):
        limits = ActionLimits(workspace_max_m=(0.405, 0.303, 0.667))
        integrator = DeltaActionIntegrator(limits)
        integrator.reset(self.initial)
        with self.assertRaises(UnsafeActionError):
            integrator.step([0.006, 0, 0, 0, 0, 0, 0.04])

    def test_workspace_can_be_disabled_for_deployment(self):
        limits = ActionLimits(workspace_max_m=(0.405, 0.303, 0.667))
        integrator = DeltaActionIntegrator(limits, enforce_workspace=False)
        integrator.reset(self.initial)
        result = integrator.step([0.006, 0, 0, 0, 0, 0, 0.04])
        np.testing.assert_allclose(result.target_tcp_wxyz[:3], [0.406, 0.1, 0.4])

    def test_latency_maps_to_skipped_steps(self):
        self.assertEqual(stale_action_steps(1_000_000_000, 1_000_000_000), 0)
        self.assertEqual(stale_action_steps(1_000_000_000, 1_050_000_000), 2)

    def test_tcp_tracking_error_uses_geodesic_rotation(self):
        target_q = Rotation.from_euler("z", 10, degrees=True).as_quat()
        position, rotation = tcp_tracking_error(
            [0.43, 0.1, 0.4, target_q[3], target_q[0], target_q[1], target_q[2]],
            self.initial,
        )
        self.assertAlmostEqual(position, 0.03)
        self.assertAlmostEqual(np.rad2deg(rotation), 10.0)

    def test_se3_stitch_anchors_first_pose_and_fades_to_new_trajectory(self):
        target = np.tile(self.initial, (10, 1))
        target[:, 0] = np.linspace(0.40, 0.49, 10)
        target_rotation = Rotation.from_euler("z", 5, degrees=True).as_quat()
        target[:, 3:] = [
            target_rotation[3],
            target_rotation[0],
            target_rotation[1],
            target_rotation[2],
        ]
        anchor_rotation = Rotation.from_euler("z", 25, degrees=True).as_quat()
        anchor = np.array(
            [
                0.46,
                0.08,
                0.42,
                anchor_rotation[3],
                anchor_rotation[0],
                anchor_rotation[1],
                anchor_rotation[2],
            ]
        )

        stitched = stitch_absolute_tcp_trajectory(
            anchor,
            target,
            blend_steps=8,
        )

        np.testing.assert_allclose(stitched[0, :3], anchor[:3], atol=1e-12)
        first_rotation = Rotation.from_quat(
            [stitched[0, 4], stitched[0, 5], stitched[0, 6], stitched[0, 3]]
        )
        expected_anchor_rotation = Rotation.from_quat(
            [anchor[4], anchor[5], anchor[6], anchor[3]]
        )
        np.testing.assert_allclose(
            first_rotation.as_matrix(),
            expected_anchor_rotation.as_matrix(),
            atol=1e-12,
        )
        np.testing.assert_allclose(stitched[7:, :3], target[7:, :3], atol=1e-12)
        for index in range(7, len(stitched)):
            actual_rotation = Rotation.from_quat(
                [
                    stitched[index, 4],
                    stitched[index, 5],
                    stitched[index, 6],
                    stitched[index, 3],
                ]
            )
            expected_rotation = Rotation.from_quat(
                [
                    target[index, 4],
                    target[index, 5],
                    target[index, 6],
                    target[index, 3],
                ]
            )
            np.testing.assert_allclose(
                actual_rotation.as_matrix(),
                expected_rotation.as_matrix(),
                atol=1e-12,
            )
        correction_norms = np.linalg.norm(
            stitched[:8, :3] - target[:8, :3],
            axis=1,
        )
        self.assertTrue(np.all(np.diff(correction_norms) <= 1e-12))
        self.assertAlmostEqual(correction_norms[-1], 0.0)

    def test_se3_stitch_rejects_a_one_step_transition(self):
        with self.assertRaises(ValueError):
            stitch_absolute_tcp_trajectory(
                self.initial,
                np.asarray([self.initial]),
                blend_steps=1,
            )

if __name__ == "__main__":
    unittest.main()
