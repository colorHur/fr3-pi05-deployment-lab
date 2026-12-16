import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from fr3_lab.pose_codec import (
    state10_from_pose_gripper,
)


class PolicyObservationTest(unittest.TestCase):
    def test_state_uses_rotation_matrix_columns(self):
        rotation = Rotation.from_euler("zyx", [20, -10, 30], degrees=True)
        q = rotation.as_quat()
        state = state10_from_pose_gripper(
            [0.4, 0.1, 0.3, q[3], q[0], q[1], q[2]],
            0.04,
        )
        expected = rotation.as_matrix()
        np.testing.assert_allclose(state[:3], [0.4, 0.1, 0.3])
        np.testing.assert_allclose(state[3:6], expected[:, 0], atol=1e-6)
        np.testing.assert_allclose(state[6:9], expected[:, 1], atol=1e-6)
        self.assertAlmostEqual(float(state[9]), 0.04, places=6)


if __name__ == "__main__":
    unittest.main()
