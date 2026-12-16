import unittest

from fr3_lab.control_lease import ControlLease


class ControlLeaseTest(unittest.TestCase):
    def test_model_claim_heartbeat_release(self):
        lease = ControlLease(clock=lambda: 0.0)
        token, _ = lease.claim_model(0.2)
        self.assertEqual(lease.snapshot()["owner"], "model")
        self.assertEqual(lease.authorize("model", token), (True, False))
        lease.heartbeat(token, 0.2)
        self.assertTrue(lease.release_model(token))
        self.assertEqual(lease.snapshot()["owner"], "teleop")

    def test_second_model_cannot_steal_active_lease(self):
        lease = ControlLease(clock=lambda: 0.0)
        token, _ = lease.claim_model(0.2)
        with self.assertRaises(PermissionError):
            lease.claim_model(0.2)
        self.assertEqual(lease.authorize("model", token), (True, False))

    def test_teleop_preempts_model(self):
        lease = ControlLease(clock=lambda: 0.0)
        token, _ = lease.claim_model(0.2)
        self.assertEqual(lease.authorize("teleop", None), (True, True))
        self.assertEqual(lease.authorize("model", token), (False, False))

    def test_expiry_is_reported_even_after_snapshot(self):
        now = 0.0
        lease = ControlLease(clock=lambda: now)
        lease.claim_model(0.1)
        now = 0.1
        self.assertEqual(lease.snapshot()["owner"], "teleop")
        self.assertTrue(lease.poll_expired())
        self.assertFalse(lease.poll_expired())


if __name__ == "__main__":
    unittest.main()
