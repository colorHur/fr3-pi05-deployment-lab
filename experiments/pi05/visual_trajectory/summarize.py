"""Recompute paired metrics directly from saved outputs, without a GPU."""

import json
from pathlib import Path

import numpy as np
import torch

from visual import SEEDS, report, schedule


def main():
    records = json.loads(Path("results/visual.json").read_text())
    pred = torch.load("predictions.pt", map_location="cpu", weights_only=True)
    assert all(
        y.shape == (192, 50, 32) and torch.isfinite(y).all() for y in pred.values()
    )
    raw = report(pred)
    names = ["two", "five", "random", "gray", "forced", "point", "path", "pair"]
    summary = {}
    for group, rows in raw.items():
        summary[group] = {"teacher_change_mse": rows["teacher_change_mse"]}
        for name in names:
            keys = [name] if name in rows else [f"{name}_{s}" for s in SEEDS]
            a = {}
            for metric in rows[keys[0]]:
                vals = [rows[k][metric] for k in keys]
                np.testing.assert_allclose(
                    vals,
                    [records["metrics"][group][k][metric] for k in keys],
                    atol=1e-7,
                    rtol=1e-5,
                )
                a[metric] = float(np.mean(vals))
            a["mse_by_seed"] = [rows[k]["mse"] for k in keys]
            summary[group][name] = a
    t = pred["teacher"]
    ids = torch.tensor(schedule("test", 4))
    assert all(i == j for i, j in zip(ids[:48], ids[-48:], strict=True))
    errors = {k: (p - t).square().mean((1, 2)) for k, p in pred.items()}
    # Publish per-frame errors rather than video pixels or action tensors.
    frame_errors = {
        "frame_ids": ids[:48].tolist(),
        "mse": {name: e.view(4, 48).mean(0).tolist() for name, e in errors.items()},
    }
    Path("results/frame_mse.json").write_text(
        json.dumps(frame_errors, indent=2, allow_nan=False) + "\n"
    )
    summary["comparisons"] = {}
    for a, b in [
        ("point", "two"),
        ("point", "five"),
        ("point", "gray"),
        ("point", "random"),
        ("point", "forced"),
        ("path", "point"),
        ("pair", "point"),
        ("pair", "two"),
        ("pair", "five"),
        ("pair", "gray"),
        ("pair", "random"),
    ]:

        def err(name):
            if name in errors:
                return errors[name]
            return torch.stack([errors[f"{name}_{seed}"] for seed in SEEDS]).mean(0)

        avg = (err(a) - err(b)).view(4, 48).mean(0)
        improvement = 1 - float(err(a).mean() / err(b).mean())
        summary["comparisons"][f"{a}_vs_{b}"] = {
            "relative_mse_decrease": improvement,
            "frames_won_of_48": int((avg < 0).sum()),
            "largest_regression_frame_id": int(ids[avg.argmax()]),
            "max_difference": float(avg.max()),
        }
    for name in names:
        a = summary["all"][name]
        print(
            name,
            *[
                round(a[k], 6)
                for k in (
                    "mse",
                    "prefix_rmse",
                    "end_rmse",
                    "delta_rel",
                    "delta_cos",
                    "delta_gain",
                )
            ],
        )
    print("sensitivity", summary["all"]["teacher_change_mse"])
    summary["timing_ms"] = {
        k: {
            key: float(np.percentile(v["samples"], p))
            for key, p in [("median", 50), ("p95", 95)]
        }
        for k, v in records["timing_ms"].items()
    }
    print(summary["timing_ms"])
    Path("results/summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
