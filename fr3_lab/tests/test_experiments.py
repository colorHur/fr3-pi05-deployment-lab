import unittest

import numpy as np

from fr3_lab.action_adapter import DeltaActionIntegrator, UnsafeActionError
from fr3_lab.control_lease import ControlLease
from fr3_lab.demos.lease import timeline
from fr3_lab.demos.pose import encode_episode, episodes, evaluate, wrong_order_error_deg
from fr3_lab.demos.sampling import pairing_trace, replay
from fr3_lab.pose_codec import state10_from_pose_gripper


class PoseReplayTest(unittest.TestCase):
    def test_training_and_deployment_agree(self):
        for frames in episodes():
            states, actions, state_err, errors = evaluate(frames)
            self.assertEqual(states.shape, (len(frames), 10))
            self.assertEqual(actions.shape, (len(frames), 7))
            self.assertLess(state_err, 1e-6)
            np.testing.assert_allclose(errors, 0, atol=1e-6)
            np.testing.assert_array_equal(actions[-1, :6], np.zeros(6))
            self.assertAlmostEqual(actions[-1, 6], frames[-1].leftRobotGripperState[0])

    def test_base_frame_rotation_and_absolute_width(self):
        a, b = episodes()[0]
        np.testing.assert_allclose(
            encode_episode([a, b])[0], [0.005, 0, 0, 0, 0, np.deg2rad(2), 0.04],
            atol=1e-7,
        )
        self.assertAlmostEqual(wrong_order_error_deg(a, b), 1.368019, places=5)

    def test_one_frame_episode_has_only_a_hold(self):
        np.testing.assert_allclose(
            encode_episode(episodes()[0][:1]), [[0, 0, 0, 0, 0, 0, 0.06]]
        )

    def test_invalid_orientation_and_nonfinite_action(self):
        with self.assertRaises(ValueError):
            state10_from_pose_gripper(np.zeros(7), 0.04)
        adapter = DeltaActionIntegrator()
        adapter.reset(episodes()[0][0].tcp_wxyz)
        with self.assertRaises(UnsafeActionError):
            adapter.step([0, 0, 0, 0, np.nan, 0, 0.04])


class SensorReplayTest(unittest.TestCase):
    def test_rate_and_freshness_tradeoff(self):
        self.assertEqual(replay(), (240, 53, 0))
        self.assertEqual(replay(source_hz=24), (240, 0, 0))
        self.assertEqual(replay(max_age_ms=30), (240, 0, 106))

    def test_mismatch_fallback_expiry_and_recovery(self):
        trace = dict(pairing_trace())
        self.assertEqual(trace[55], {"rgb": "image-1", "marker": "points-1"})
        self.assertIn("stale source data", trace[65])
        self.assertEqual(trace[70], {"rgb": "image-2", "marker": "points-2"})


class LeaseReplayTest(unittest.TestCase):
    def test_preemption_is_distinct_from_timeout(self):
        events = list(timeline())
        self.assertEqual(events[2][2:], (True, "model", 125))
        self.assertEqual(events[3][2:], (True, "teleop", None))
        self.assertEqual([e[2] for e in events[4:]], [False, True, False, False, True, False])

    def test_old_token_cannot_renew_or_release_new_lease(self):
        lease = ControlLease(clock=lambda: 0.0)
        old, _ = lease.claim_model(0.25)
        lease.authorize("teleop", None)
        self.assertFalse(lease.poll_expired())
        new, _ = lease.claim_model(0.25)
        with self.assertRaises(PermissionError):
            lease.heartbeat(old, 1.0)
        with self.assertRaises(PermissionError):
            lease.release_model(old)
        self.assertTrue(lease.authorize("model", new)[0])
        self.assertEqual(lease.snapshot()["lease_remaining_ms"], 250)
