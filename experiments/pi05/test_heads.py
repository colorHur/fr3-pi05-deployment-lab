"""CPU tests for the paired evidence. Torch-specific tests are optional."""

import json
import unittest
from pathlib import Path

from summarize_heads import summarize

try:
    import torch

    from distill_heads import residual_fit
except ModuleNotFoundError as ex:
    if ex.name not in ("torch", "numpy"):
        raise
    torch = None


class Evidence(unittest.TestCase):
    def test_matched(self):
        data = json.loads((Path(__file__).parent / "results/heads.json").read_text())
        stats = summarize(data)
        self.assertEqual(stats["576"]["paired_wins"]["post_mlp"], 42)
        data["heads"]["72000"]["64"]["two"][0] += 1
        with self.assertRaises(ValueError):
            summarize(data)

    @unittest.skipIf(torch is None, "requires torch")
    def test_intercept_and_velocity_sign(self):
        h = torch.arange(8, dtype=torch.float64).reshape(1, 8, 1)
        naive = 3 * h + 4
        target = h - 1
        dw, db = residual_fit(h, 2 * (naive - target), ridge=0)
        torch.testing.assert_close(naive - (h @ dw.T + db) / 2, target)

    @unittest.skipIf(torch is None, "requires torch")
    def test_rank_deficient_features(self):
        h = torch.ones(2, 3, 4)
        w, b = residual_fit(h, torch.full((2, 3, 2), 2.0))
        self.assertEqual(w.abs().sum().item(), 0)
        self.assertEqual(b.tolist(), [2.0, 2.0])


if __name__ == "__main__":
    unittest.main()
