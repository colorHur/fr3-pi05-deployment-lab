"""Stress test the frozen corrector, varying the length of synthetic prefix only."""

import json
from pathlib import Path

import numpy as np
import torch

from experiment import Corrector, compare
from expert import Expert, read_weights, synthetic


@torch.no_grad()
def check(path):
    model = Expert(read_weights(), torch.bfloat16)
    student = Corrector().cuda().eval()
    student.load_state_dict(
        torch.load(path / "correction.pt", map_location="cuda", weights_only=True)
    )
    stats = {}
    for p in (64, 576):
        batches = []
        for i in range(6):
            x, k = synthetic(33100 + i, 8, 576)
            k = k[..., :p, :].bfloat16().contiguous()
            y = model.sample(x, k, 10)
            v = model.sample(x, k, 2)
            z = student(x, v)
            m = model.sample(x, k, 5)
            batches.append(torch.stack([v, z, m, y]))
        a, b, c, y = torch.cat(batches, 1)
        e1 = (a - y).square().mean((1, 2))
        e2 = (b - y).square().mean((1, 2))
        stats[p] = {
            "n": len(y),
            "two": compare(a, y),
            "two_distilled": compare(b, y),
            "five": compare(c, y),
            "wins": int((e2 < e1).sum()),
            "mse_reduction": float(1 - e2.mean() / e1.mean()),
        }
        np.savez_compressed(
            path / f"shift-{p}.npz",
            two=a.cpu().numpy(),
            corrected=b.cpu().numpy(),
            five=c.cpu().numpy(),
            teacher=y.cpu().numpy(),
        )
        print(p, stats[p])
    (path / "shift.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    import sys

    check(Path(sys.argv[1]))
