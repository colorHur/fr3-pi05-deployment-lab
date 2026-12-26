"""Describe where the small-angle surrogate ceases to match SO(3) composition."""

import json
from pathlib import Path

import numpy as np
import torch
from analyze import angle, check, rotations

from trajectory import apply


def run():
    path = Path("openloop.npz")
    check(path.read_bytes())
    with np.load(path, allow_pickle=False) as f:
        x = f["predicted"][:, :, :6]
        xyz = f["position"]
    maps = torch.load("heads/temporal.pt", weights_only=True)
    out = {"rotation_scale": {}, "methods": {}}
    rms = lambda v: float(np.sqrt(np.mean(v**2)))
    gt_dist = 1000 * np.linalg.norm(x[:, :, :3].cumsum(1) - xyz, axis=-1)
    out["original_window_mean_rmse_mm"] = float(np.sqrt((gt_dist**2).mean(1)).mean())
    out["original_pooled_rmse_mm"] = rms(gt_dist)
    out["original_step_rotation_p95_mrad"] = float(
        1000 * np.percentile(np.linalg.norm(x[:, :, 3:], axis=-1), 95)
    )
    for scale in (1, 5, 10, 25, 50):
        a = x[:, :, 3:] * scale
        r = rotations(a)
        gap = angle(r, a.cumsum(1)) * 1000
        row = {
            "linear_vs_exact_mrad": rms(gap),
            "linear_vs_exact_end_mrad": rms(gap[:, -1]),
        }
        for mode in ["dct", "point", "path", "lie"]:
            w = maps["k4_" + mode]
            q = apply(w, torch.tensor(x)).numpy()
            geo = angle(rotations(q[:, :, 3:] * scale), r) * 1000
            row[mode + "_mrad"] = rms(geo)
            row[mode + "_end_mrad"] = rms(geo[:, -1])
            if scale == 1:
                p = 1000 * np.linalg.norm(
                    (q[:, :, :3] - x[:, :, :3]).cumsum(1), axis=-1
                )
                q_gt = 1000 * np.linalg.norm(q[:, :, :3].cumsum(1) - xyz, axis=-1)
                out["methods"][mode] = {
                    "pos_by_step_mm": np.sqrt((p * p).mean(0)).tolist(),
                    "rot_by_step_mrad": np.sqrt((geo * geo).mean(0)).tolist(),
                    "gt_window_mean_rmse_mm": float(
                        np.sqrt((q_gt * q_gt).mean(1)).mean()
                    ),
                    "gt_improved_windows": int(
                        ((q_gt * q_gt).mean(1) < (gt_dist * gt_dist).mean(1)).sum()
                    ),
                    "max_position_error_mm": float(p.max()),
                    "max_position_index": list(
                        map(int, np.unravel_index(p.argmax(), p.shape))
                    ),
                    "max_rotation_error_mrad": float(geo.max()),
                    "max_rotation_index": list(
                        map(int, np.unravel_index(geo.argmax(), geo.shape))
                    ),
                }
        out["rotation_scale"][str(scale)] = row
    Path("results/stress.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    for scale, row in out["rotation_scale"].items():
        print(
            scale,
            *[
                round(row[k], 7)
                for k in [
                    "linear_vs_exact_mrad",
                    "dct_mrad",
                    "point_mrad",
                    "path_mrad",
                    "lie_mrad",
                ]
            ],
        )
    print(out["original_window_mean_rmse_mm"], out["original_step_rotation_p95_mrad"])
    for k, r in out["methods"].items():
        print(
            k,
            r["gt_window_mean_rmse_mm"],
            r["gt_improved_windows"],
            r["max_position_error_mm"],
            r["max_rotation_error_mrad"],
        )


if __name__ == "__main__":
    run()
