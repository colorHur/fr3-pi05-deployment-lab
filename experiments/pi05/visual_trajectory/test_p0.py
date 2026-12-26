import json
import unittest
from pathlib import Path

import numpy as np
import torch
from analyze import check, rotations
from scipy.spatial.transform import Rotation

from codec import Codec
from trajectory import apply, basis, fixed_encoder, geodesic, integrate
from visual import metrics, schedule, solve


class Physical(unittest.TestCase):
    def test_left_multiplication_large_angles_and_sign(self):
        v = torch.randn(
            8, 16, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(87)
        )
        q = integrate(v)
        ref = (
            Rotation.from_rotvec(rotations(v.numpy()).reshape(-1, 3))
            .as_quat()
            .reshape(8, 16, 4)
        )
        self.assertLess(float(geodesic(q, torch.from_numpy(ref)).max()), 1e-12)
        self.assertLess(float(geodesic(q, -q).max()), 1e-12)

    def test_rot_gradient_at_rest(self):
        x = torch.zeros(2, 16, 3, dtype=torch.float64, requires_grad=True)
        y = integrate(x)
        geodesic(y, y.detach()).square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_dc_and_full_rank(self):
        x = torch.randn(7, 16, 6, dtype=torch.float64)
        for k in (2, 4, 8, 16):
            b = basis(k)
            w = torch.stack([torch.stack([fixed_encoder(k, 1.0), b])] * 2)
            y = apply(w, x)
            torch.testing.assert_close(y.sum(1), x.sum(1), atol=1e-12, rtol=0.0)
            if k == 16:
                torch.testing.assert_close(y, x, atol=1e-12, rtol=0.0)

    def test_frozen_windows(self):
        check(Path("openloop.npz").read_bytes())
        d = json.loads(Path("results/trajectory.json").read_text())
        self.assertEqual(
            [d["groups"][k]["n"] for k in ["all", "pen", "tape"]], [186, 91, 95]
        )
        w = torch.load("heads/temporal.pt", weights_only=True)
        with np.load("openloop.npz", allow_pickle=False) as z:
            x = z["predicted"][:, :, :6]
        for name, a in w.items():
            y = apply(a, torch.tensor(x)).numpy()
            dist = np.linalg.norm((x[:, :, :3] - y[:, :, :3]).cumsum(1), axis=2)
            self.assertAlmostEqual(
                1000 * np.sqrt(np.mean(dist**2)),
                d["groups"]["all"][name]["pos_mm"]["rmse"],
                places=9,
            )

    def test_wire_size_and_gripper(self):
        x = np.random.default_rng(10).normal(size=(16, 7)).astype("<f4")
        weights = torch.stack([torch.stack([basis(4)] * 2)] * 2)
        for mode, n in [("fp32", 160), ("mixed", 124), ("fp16", 112)]:
            c = Codec(weights, mode)
            packed = c.pack(x)
            self.assertEqual(len(packed), n)
            self.assertEqual(c.unpack(packed)[:, 6].tobytes(), x[:, 6].tobytes())
            with self.assertRaises(ValueError):
                c.unpack(packed[:-1])
            with self.assertRaises(ValueError):
                c.pack(x * np.nan)


class Distill(unittest.TestCase):
    def test_schedule(self):
        frames = json.loads(Path("results/frames.json").read_text())["frames"]
        for split, r in [("train", 3), ("test", 4)]:
            ids = schedule(split, r)
            self.assertEqual(len(ids), 48 * r)
            self.assertEqual(len(set(ids)), 48)
            self.assertTrue(all(frames[i]["split"] == split for i in ids))
            for i, j in zip(ids[::2], ids[1::2], strict=True):
                self.assertEqual(frames[i]["source"], frames[j]["source"])
                self.assertGreater(frames[j]["seconds"], frames[i]["seconds"])
        self.assertFalse(set(schedule("train", 3)) & set(schedule("test", 4)))

    def test_normal_equations(self):
        g = torch.Generator().manual_seed(34)
        h = torch.randn(6, 5, 7, generator=g, dtype=torch.float64) + 2
        r = torch.randn(6, 5, 3, generator=g, dtype=torch.float64) - 1
        lam = 0.01 * (h - h.mean((0, 1))).square().sum() / 7
        for mode in ["point", "path", "pair"]:
            w, b = solve(h, r, mode)
            w.requires_grad_()
            b.requires_grad_()
            err = h @ w.T + b - r
            val = err.square().sum() + lam * w.square().sum()
            if mode == "path":
                val = val + (err.cumsum(1).square() / torch.arange(1, 6)[:, None]).sum()
            if mode == "pair":
                val = val + (err[::2] - err[1::2]).square().sum()
            val.backward()
            self.assertLess(float(w.grad.norm() + b.grad.norm()), 1e-9)

    def test_identity_and_frame_swap(self):
        x = torch.randn(4, 50, 32)
        a = metrics(x, x)
        self.assertEqual(a["mse"], 0.0)
        self.assertAlmostEqual(a["delta_cos"], 1.0, places=5)
        y = x.view(-1, 2, 50, 32).flip(1).reshape_as(x)
        b = metrics(y, x)
        self.assertEqual(b["swap_mse"], 0.0)
        self.assertAlmostEqual(b["delta_cos"], -1.0, places=5)


if __name__ == "__main__":
    unittest.main()
