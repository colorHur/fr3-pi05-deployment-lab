"""Export paired scalar errors from a local run without distributing model outputs."""

import argparse
import json
from pathlib import Path

import numpy as np


def errors(pred, target):
    if pred.shape != (48, 50, 32) or target.shape != pred.shape:
        raise ValueError("Expected 48 held-out action blocks of shape 50x32")
    return ((pred.astype("float64") - target) ** 2).mean(axis=(1, 2)).tolist()


def collect(root):
    rows = {}
    with np.load(root / "pairs.npz", allow_pickle=False) as f:
        n = int(f["train_n"])
        y = f["long"][n:]
        x = f["short"][n:]
        b = (f["long"][:n] - f["short"][:n]).mean(axis=(0, 1))
        import torch

        from experiment import Corrector

        model = Corrector().eval()
        model.load_state_dict(
            torch.load(root / "correction.pt", map_location="cpu", weights_only=True)
        )
        with torch.no_grad():
            pred = model(torch.from_numpy(f["noise"][n:]), torch.from_numpy(x)).numpy()
        rows["pilot"] = {
            k: errors(v, y)
            for k, v in {
                "two": x,
                "two_mean_bias": x + b,
                "two_distilled": pred,
                "five": f["mid"][n:],
            }.items()
        }
    for p in (64, 576):
        with np.load(root / f"shift-{p}.npz", allow_pickle=False) as f:
            rows[f"shift-{p}"] = {
                k: errors(f[src], f["teacher"])
                for k, src in [
                    ("two", "two"),
                    ("two_distilled", "corrected"),
                    ("five", "five"),
                ]
            }
    for p in (64, 320, 576):
        with np.load(root / "mixed" / f"test-{p}.npz", allow_pickle=False) as f:
            rows[f"mixed-{p}"] = {
                k: errors(f[k], f["teacher"])
                for k in ("two", "short_only", "mixed", "mixed_length")
            }
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    a.output.write_text(json.dumps(collect(a.root), allow_nan=False, indent=2) + "\n")
