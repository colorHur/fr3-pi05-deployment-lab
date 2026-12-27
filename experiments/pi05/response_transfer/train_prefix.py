"""Execution-window weighted readouts. Train on the original 48 frames only."""

import hashlib
import json
import time
from pathlib import Path

import torch

from expert import read_weights
from readout import ReadoutExpert
from visual import SEEDS, batches, infer, schedule


def windows():
    rtc = json.loads(Path("rtc.json").read_text())
    rows = [
        ch
        for run in rtc["runs"]
        if run["horizon"] == 32 and run["initial_latency_ms"] == 450
        for ch in run["chunks"][1:]
    ]
    assert len(rows) == 12
    t = torch.arange(50, dtype=torch.double)
    keep = torch.stack(
        [
            (
                (t >= ch["skipped_steps"])
                & (t < ch["skipped_steps"] + ch["command_count"])
            ).double()
            for ch in rows
        ]
    ).mean(0)
    assert keep.sum() == 22 and keep[10:32].min() == 1
    return {
        "all": torch.ones_like(t),
        "front6": 1 + 3 * (t < 6).double(),
        "front16": 1 + 3 * (t < 16).double(),
        "decay": 1 + 3 * torch.exp(-t / 6),
        "hard6": (t < 6).double(),
        "rtc": 1 + 3 * keep,
    }


SPECS = {
    "point": ("all", False),
    "pair": ("all", True),
    "front6": ("front6", False),
    "front16": ("front16", False),
    "decay": ("decay", False),
    "hard6": ("hard6", False),
    "rtc": ("rtc", False),
    "pair6": ("front6", True),
    "pair_rtc": ("rtc", True),
}


def weighted_fit(h, r, weight, paired):
    """Solve sum w||HW+b-R||² + paired differences + fixed ridge, no intercept penalty."""
    a, b = h.double(), r.double()
    mu, nu = a.mean((0, 1)), b.mean((0, 1))
    a, b = a - mu, b - nu
    n = a.size(2)
    w = (weight / weight.mean()).sqrt().reshape(1, -1, 1)
    z = torch.cat((a, torch.ones_like(a[:, :, :1]), b), dim=-1)
    # Same lambda for every choice of weights on the same activations.
    lam = 0.01 * a.square().sum() / n
    z = z * w
    u = z.flatten(0, 1)
    gram = u.T @ u
    if paired:
        du = ((z[::2] - z[1::2]) / (2**0.5)).flatten(0, 1)
        gram.add_(du.T @ du, alpha=2.0)
    gram.diagonal()[:n].add_(lam)
    coef = torch.linalg.solve(gram[: n + 1, : n + 1], gram[: n + 1, n + 1 :])
    return coef[:-1].T, coef[-1] + nu - mu @ coef[:-1]


def head(m, rows, spec):
    h, r = [torch.cat(xs).cpu() for xs in zip(*rows, strict=True)]
    dw, db = weighted_fit(h, r, windows()[spec[0]], spec[1])
    return tuple(
        (m.w["action_out_proj." + key].cpu().double() + delta).to(
            device="cuda", dtype=m.dtype
        )
        for key, delta in [("weight", dw), ("bias", db)]
    )


def train(m, kv, seed):
    ids = schedule("train", 3)
    first, targets = [], []
    for x, k in batches(kv, ids, seed):
        mid, y = m.trace(x, k)
        u, h = m.advance(x, k, 0, 2)
        first.append((h, 2 * (u - mid)))
        targets.append(y)
    prior = torch.load(f"heads/{seed}.pt", map_location="cpu", weights_only=True)
    models = {}
    for name, spec in SPECS.items():
        w1 = head(m, first, spec)
        second = []
        for (x, k), y in zip(batches(kv, ids, seed), targets, strict=True):
            mid, _ = m.advance(x, k, 0, 2, w1)
            u, h = m.advance(mid, k, 1, 2)
            second.append((h, 2 * (u - y)))
        models[name] = (w1, head(m, second, spec))
        if name in ("point", "pair"):
            for a, b in zip(models[name], prior[name], strict=True):
                for x, y in zip(a, b, strict=True):
                    torch.testing.assert_close(x.cpu(), y, rtol=0, atol=0)
        print(seed, name, flush=True)
    return models


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    m = ReadoutExpert(read_weights(), torch.bfloat16)
    m.head = None
    kv = torch.load("prefix.pt", map_location="cpu", weights_only=True).cuda()
    old = torch.load("predictions.pt", map_location="cpu", weights_only=True)
    result = infer(m, kv, {}, base=True)
    for name, y in result.items():
        torch.testing.assert_close(y, old[name], rtol=0, atol=0)
    for seed in SEEDS:
        models = train(m, kv, seed)
        torch.save(
            {n: [tuple(t.cpu() for t in h) for h in v] for n, v in models.items()},
            f"trained/{seed}.pt",
        )
        out = infer(m, kv, models)
        for n, y in out.items():
            assert torch.isfinite(y).all()
            key = f"{n}_{seed}"
            if n in ("point", "pair"):
                torch.testing.assert_close(y, old[key], rtol=0, atol=0)
            result[key] = y
        torch.save(result, "trained/late.pt")
        print("seed seconds", seed, time.monotonic() - start)
    meta = {
        "seed": SEEDS,
        "train": schedule("train", 3),
        "test": schedule("test", 4),
        "noise_test": 99001,
        "specs": SPECS,
        "weights": {k: (v / v.mean()).tolist() for k, v in windows().items()},
        "elapsed": time.monotonic() - start,
        "rtc_sha256": hashlib.sha256(Path("rtc.json").read_bytes()).hexdigest(),
        "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "reproduced_original_exactly": True,
    }
    Path("results2/training.json").write_text(json.dumps(meta, indent=2))
    print("done", meta["elapsed"], meta["peak_MiB"])


if __name__ == "__main__":
    main()
