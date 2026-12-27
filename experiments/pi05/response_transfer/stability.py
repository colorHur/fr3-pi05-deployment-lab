"""Follow-up after observing seed spread. Add seven seeds, same real test core."""

import sys
import time
from statistics import median

import torch

from distill import (
    SEEDS,
    SOURCES,
    SPECS,
    apply_head,
    indices,
    jsonread,
    jsonwrite,
    model,
    noise,
    read,
    train,
)
from evaluate import REPS, TEST_SEED
from metrics import contrast, patterns

NEW = list(range(81004, 81011))
ALL = [*SEEDS, *NEW]
SELECT = {k: SPECS[k] for k in ["point", "vision", "joint"]}
NAMES = [v + "_" + p for v in ("clean", "roi") for p in ("put", "open", "close")]


@torch.no_grad()
def main():
    start = time.monotonic()
    m = model()
    bank = read("probe.pt")
    heads = {}
    for src in SOURCES:
        kv = bank.index_select(2, torch.tensor(indices(src))).cuda()
        for seed in NEW:
            data = train(m, kv, seed, SELECT)
            torch.save(data, f"models/{src}-{seed}.pt")
            for tag, p in data.items():
                heads[f"{src}/{tag}/{seed}"] = [tuple(x.cuda() for x in w) for w in p]
            print(src, seed, round(time.monotonic() - start, 2), flush=True)
        del kv
    del bank
    z = noise(TEST_SEED, REPS).cuda()
    info = jsonread("outputs/bank.json")
    for i, t in enumerate(SOURCES):
        kv = read(t + ".pt").cuda()
        result = {}
        for name in NAMES:
            ix = info["sources"][t]["idx"][name]
            offset = ix[0] - 96 * i
            k = kv[:, :, offset : offset + 8]
            rows = {}
            for x in z:
                _, h = m.advance(x, k, 0, 2)
                for key, (w1, w2) in heads.items():
                    y = m.advance(apply_head(x, h, w1), k, 1, 2, w2)[0]
                    rows.setdefault(key, []).append(y.cpu())
            result[name] = {key: torch.stack(x) for key, x in rows.items()}
            print(t, name, round(time.monotonic() - start, 2), flush=True)
        torch.save(result, f"outputs/{t}-seeds.pt")
        del kv
    jsonwrite(
        "outputs/extension.json",
        {
            "seeds": NEW,
            "seconds": time.monotonic() - start,
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        },
    )


def compute(d, t, src):
    def evaluate(keys):
        a = {k: torch.stack([d[k][key] for key in keys]).double() for k in NAMES}
        return {
            "core": torch.stack(list(a.values()), dim=1),
            **{
                k: contrast(a, patterns(False)[k])
                for k in ["language", "vision", "interaction"]
            },
        }

    teacher = evaluate(["teacher"])
    metrics = {k: {} for k in teacher}
    for method in SELECT:
        pred = evaluate([f"{src}/{method}/{seed}" for seed in ALL])
        for key, y in pred.items():
            delta = (y - teacher[key]).flatten(1)
            v = (
                delta.square().mean(1)
                if key == "core"
                else delta.norm(dim=1) / teacher[key].norm()
            )
            metrics[key][method] = {"seeds": v.tolist(), "mean": float(v.mean())}
    for row in metrics.values():
        base = torch.tensor(row["point"]["seeds"], dtype=torch.double)
        for r in row.values():
            new = torch.tensor(r["seeds"], dtype=torch.double)
            ratios = (100 * (1 - new / base)).tolist()
            loo = 100 * (1 - (new.sum() - new) / (base.sum() - base))
            r.update(
                pooled_drop=100 * (1 - r["mean"] / row["point"]["mean"]),
                paired_drop=ratios,
                median=median(ratios),
                wins=int((new < base).sum()),
                loo_range=[float(loo.min()), float(loo.max())],
                extra_only_drop=float(100 * (1 - new[3:].sum() / base[3:].sum())),
            )
    return metrics


def stats():
    doc = {}
    for t in SOURCES:
        extra = read(f"outputs/{t}-seeds.pt")
        old = read(f"outputs/{t}-pred.pt")
        for name in NAMES:
            assert not set(extra[name]) & set(old[name])
            old[name].update(extra[name])
        doc[t] = {src: compute(old, t, src) for src in SOURCES}
        for src, metrics in doc[t].items():
            if src == t:
                continue
            for k, row in metrics.items():
                for m in ["joint", "vision"]:
                    r = row[m]
                    print(
                        src,
                        "->",
                        t,
                        k,
                        m,
                        "aggregate, median, wins, extra only, leave-one-out",
                        *[
                            round(r[n], 2)
                            for n in [
                                "pooled_drop",
                                "median",
                                "wins",
                                "extra_only_drop",
                            ]
                        ],
                        *[round(x, 2) for x in r["loo_range"]],
                    )
    gaps = {
        t: {
            k: {
                m: 100 * (doc[t][s][k][m]["mean"] / doc[t][t][k][m]["mean"] - 1)
                for m in SELECT
            }
            for k in doc[t][t]
        }
        for t, s in [("quest", "pen"), ("pen", "quest")]
    }
    jsonwrite(
        "outputs/stability.json", {"seeds": ALL, "metrics": doc, "cross_gap_pct": gaps}
    )


if __name__ == "__main__":
    if "gpu" in sys.argv:
        main()
    stats()
