import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from analyze import compress, decomposition, events, horizon, rotations


class OpenLoopTests(unittest.TestCase):
    def test_no_cross_and_negative_cross(self):
        a = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        self.assertEqual(decomposition(a)["cross_mm2"], 0)
        a[0, 1] = [-1.0, 0.0, 0.0]
        self.assertEqual(decomposition(a)["cross_mm2"], -2)
        self.assertIsNone(decomposition(a)["cross_fraction"])

    def test_dct_conserves_translation(self):
        a = np.random.default_rng(923).normal(size=(3, 16, 6))
        for k in [1, 2, 4, 8, 16]:
            np.testing.assert_allclose(compress(a, k).sum(1), a.sum(1), atol=1e-10)
        np.testing.assert_allclose(compress(a, 16), a, atol=1e-10)
        with self.assertRaises(ValueError):
            compress(a, 0)

    def test_event_accounting(self):
        ref = np.array([[0, 0, 1, 1], [1, 1, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]], bool)
        pred = np.array([[0, 1, 1, 1], [1, 1, 1, 0], [0, 0, 0, 0], [1, 0, 1, 1]], bool)
        g = events(ref, pred)
        self.assertEqual(
            (g["early"], g["late"], g["miss"], g["false_edges"]), (1, 1, 1, 2)
        )
        self.assertEqual(g["delays_steps"], [-1, 1])

    def test_left_composition(self):
        x, y = Rotation.from_rotvec([[1.0, 0, 0], [0, 1.0, 0]])
        v = rotations(np.array([[[1.0, 0, 0], [0, 1.0, 0]]]))
        np.testing.assert_allclose(v[0, 1], (y * x).as_rotvec())
        self.assertFalse(np.allclose(v[0, 1], (x * y).as_rotvec()))

    def test_endpoint_and_peak_are_distinct(self):
        rows = horizon(np.array([[[11.0, 0, 0], [0, 0, 0]]]))
        self.assertEqual((rows[-1]["above_10mm"], rows[-1]["ever_above_10mm"]), (0, 1))
