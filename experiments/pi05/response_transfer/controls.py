"""Exploratory controls after the primary folds. No fit on held-out data."""

import sys
import time

import torch

from distill import (
    SEEDS,
    SOURCES,
    apply_head,
    indices,
    jsonread,
    jsonwrite,
    model,
    noise,
    read,
    train,
)
from evaluate import REPS, TARGETS, TEST_SEED
from metrics import summarize

EXTRA = {"weak": (0.25, 0.25, 0.25), "trace": (1, 1, 1), "mismatch": (1, 1, 1)}


@torch.no_grad()
def main():
    start = time.monotonic()
    m = model()
    bank = read("probe.pt")
    heads = {}
    for src in SOURCES:
        kv = bank.index_select(2, torch.tensor(indices(src))).cuda()
        for seed in SEEDS:
            fitted = train(m, kv, seed, {**EXTRA, "joint": (1, 1, 1)})
            prior = read(f"models/{src}-{seed}.pt")["joint"]
            for a, b in zip(prior, fitted.pop("joint"), strict=True):
                for u, v in zip(a, b, strict=True):
                    torch.testing.assert_close(u, v, rtol=0, atol=0)
            torch.save(fitted, f"models/extra-{src}-{seed}.pt")
            for key, v in fitted.items():
                heads[f"{src}/{key}/{seed}"] = [tuple(t.cuda() for t in hw) for hw in v]
            print(src, seed, round(time.monotonic() - start, 2), flush=True)
        del kv
    del bank
    z = noise(TEST_SEED, REPS).cuda()
    bank = jsonread("outputs/bank.json")
    for i, t in enumerate(TARGETS):
        kv = read(t + ".pt").cuda()
        saved = {}
        for j, (name, ix) in enumerate(bank["sources"][t]["idx"].items()):
            assert ix == list(range(i * 96 + j * 8, i * 96 + j * 8 + 8))
            k = kv[:, :, 8 * j : 8 * j + 8]
            rows = {}
            for x in z:
                _, h = m.advance(x, k, 0, 2)
                for key, (a, b) in heads.items():
                    y = m.advance(apply_head(x, h, a), k, 1, 2, b)[0]
                    rows.setdefault(key, []).append(y.cpu())
            saved[name] = {k: torch.stack(v) for k, v in rows.items()}
            assert all(torch.isfinite(v).all() for v in saved[name].values())
        torch.save(saved, f"outputs/{t}-controls.pt")
        del kv
        print(t, round(time.monotonic() - start, 2), flush=True)
    jsonwrite(
        "outputs/controls.json",
        {
            "weights": EXTRA,
            "exact_joint_heads": 6,
            "seconds": time.monotonic() - start,
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        },
    )


def stats():
    for t in TARGETS:
        raw = read(f"outputs/{t}-pred.pt")
        extra = read(f"outputs/{t}-controls.pt")
        assert set(extra) == set(raw)
        for k, v in extra.items():
            assert not set(raw[k]) & set(v)
            raw[k].update(v)
        out = {}
        for src in SOURCES:
            scores = summarize(raw, t, src, ["point", "joint", *EXTRA])
            out[src] = scores
            print(src, "->", t, "language vision interaction core")
            for method in ["joint", *EXTRA]:
                print(
                    method,
                    *[
                        round(scores["all"][m][method]["reduction_pct"], 2)
                        for m in ["language", "vision", "interaction", "core"]
                    ],
                )
        jsonwrite(f"outputs/{t}-controls.json", out)


if __name__ == "__main__":
    if "gpu" in sys.argv:
        main()
    stats()
