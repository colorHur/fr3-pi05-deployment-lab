"""Matched test inputs for within-video, cross-video and external simulation evaluation."""

import time
from pathlib import Path

import torch

from distill import (
    SEEDS,
    SOURCES,
    SPECS,
    apply_head,
    jsonread,
    jsonwrite,
    model,
    noise,
    read,
)

TEST_SEED = 89011
REPS = 3
TARGETS = (*SOURCES, "sim")


def load_heads():
    result = {}
    for src in SOURCES:
        for seed in SEEDS:
            heads = read(f"models/{src}-{seed}.pt")
            for tag in SPECS:
                result[f"{src}/{tag}/{seed}"] = [
                    tuple(v.cuda() for v in w) for w in heads[tag]
                ]
    return result


@torch.no_grad()
def main():
    start = time.monotonic()
    m = model()
    heads = load_heads()
    bank = jsonread("outputs/bank.json")
    logs = {
        "test_seed": TEST_SEED,
        "reps": REPS,
        "frames": 8,
        "sources": {},
        "direct_checks": 0,
    }
    z = noise(TEST_SEED, REPS).cuda()
    # Reuse exactly the same noise for all input conditions and test videos.
    for i, target in enumerate(TARGETS):
        kv = read(target + ".pt").cuda()
        assert kv.shape == (18, 2, 96, 1, 401, 256)
        saved = {}
        for j, (cond, ix) in enumerate(bank["sources"][target]["idx"].items()):
            assert ix == list(range(i * 96 + j * 8, i * 96 + j * 8 + 8))
            k = kv[:, :, j * 8 : j * 8 + 8]
            out = {}
            for rep, x in enumerate(z):
                values = {"teacher": m.sample(x, k, 10), "five": m.sample(x, k, 5)}
                u, h = m.advance(x, k, 0, 2)
                values["two"] = m.advance(u, k, 1, 2)[0]
                for key, (a, b) in heads.items():
                    mid = apply_head(x, h, a)
                    y = m.advance(mid, k, 1, 2, b)[0]
                    if rep == 0 and j == 0:
                        direct = m.two(x, k, (a, b))[1]
                        torch.testing.assert_close(direct, y, atol=0, rtol=0)
                        logs["direct_checks"] += 1
                    values[key] = y
                for key, y in values.items():
                    out.setdefault(key, []).append(y.cpu())
            saved[cond] = {key: torch.stack(v) for key, v in out.items()}
            assert all(torch.isfinite(v).all() for v in saved[cond].values())
            print(target, cond, round(time.monotonic() - start, 2), flush=True)
        torch.save(saved, Path("outputs") / (target + "-pred.pt"))
        logs["sources"][target] = list(saved)
        del kv
    logs.update(
        seconds=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    jsonwrite("outputs/eval.json", logs)


if __name__ == "__main__":
    main()
