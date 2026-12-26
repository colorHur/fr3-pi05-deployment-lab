"""Two-segment readout distillation on matched image/noise pairs. No robot I/O."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from distill_heads import ReadoutExpert
from expert import REV, read_weights

SEEDS = [71000, 72000, 73000]


def schedule(which, repeats):
    start = 0 if which == "train" else 24
    # Within source, match pairs 12 frames apart. Adjacent rows share z.
    return [
        i + offset
        for _ in range(repeats)
        for offset in (start, start + 48)
        for j in range(12)
        for i in (j, j + 12)
    ]


def batches(kv, ids, seed, condition="real"):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(len(ids) // 2, 50, 32, generator=gen).repeat_interleave(2, 0)
    for i in range(0, len(ids), 8):
        indices = ids[i : i + 8]
        if condition == "gray":
            indices = [96] * len(indices)
        if condition == "random":
            # Matched length and batch. Deterministic regeneration for the second stage.
            noise = torch.Generator(device="cuda").manual_seed(seed + 500000 + i)
            keys = torch.randn(
                18,
                2,
                len(indices),
                1,
                401,
                256,
                device="cuda",
                generator=noise,
                dtype=torch.bfloat16,
            )
        else:
            keys = kv.index_select(2, torch.as_tensor(indices, device=kv.device))
        yield x[i : i + 8].cuda(), keys


def solve(h, r, mode):
    # Minimize ||R-HW||^2 plus an optional term ||C(R-HW)||^2.
    # Add the constant before applying C so the intercept is transformed as well.
    a, b = h.double(), r.double()
    mu, nu = a.mean((0, 1)), b.mean((0, 1))
    a, b = a - mu, b - nu
    a = torch.cat((a, torch.ones_like(a[:, :, :1])), -1)
    z = torch.cat((a, b), -1)
    flat = z.flatten(0, 1)
    gram = flat.T @ flat
    n = a.shape[-1]
    ridge = gram.diagonal()[: n - 1].mean().clamp_min(1e-12) * 0.01
    if mode == "path":
        denom = torch.arange(1, z.size(1) + 1, device=z.device, dtype=z.dtype).sqrt()
        cz = (z.cumsum(1) / denom[:, None]).flatten(0, 1)
        gram.add_(cz.T @ cz)
    elif mode == "pair":
        cz = ((z[::2] - z[1::2]) / (2**0.5)).flatten(0, 1)
        gram.add_(cz.T @ cz, alpha=2.0)
    elif mode != "point":
        raise ValueError(mode)
    gram.diagonal()[: n - 1].add_(ridge)
    w = torch.linalg.solve(gram[:n, :n], gram[:n, n:])
    return w[:-1].T, w[-1] + nu - mu @ w[:-1]


def fit_head(model, rows, mode):
    h, r = [torch.cat(col) for col in zip(*rows, strict=True)]
    dw, db = solve(h.cpu(), r.cpu(), mode)
    return tuple(
        (model.w["action_out_proj." + key].cpu().double() + delta).to(
            device="cuda", dtype=model.dtype
        )
        for key, delta in [("weight", dw), ("bias", db)]
    )


def train(m, kv, seed, condition):
    ids = schedule("train", 3)
    first, forced, targets = [], [], []
    for x, k in batches(kv, ids, seed, condition):
        mid, y = m.trace(x, k)
        u, h = m.advance(x, k, 0, 2)
        first.append((h, 2 * (u - mid)))
        if condition == "real":
            v, h2 = m.advance(mid, k, 1, 2)
            forced.append((h2, 2 * (v - y)))
        targets.append(y)
    models = {}
    for mode in ["point", "path", "pair"] if condition == "real" else ["point"]:
        w1 = fit_head(m, first, mode)
        rows = []
        for (x, k), y in zip(batches(kv, ids, seed, condition), targets, strict=True):
            mid, _ = m.advance(x, k, 0, 2, w1)
            u, h = m.advance(mid, k, 1, 2)
            rows.append((h, 2 * (u - y)))
        label = condition if condition != "real" else mode
        models[label] = (w1, fit_head(m, rows, mode))
        if condition == "real" and mode == "point":
            models["forced"] = (w1, fit_head(m, forced, mode))
    return models


def diff(y):
    return y[::2] - y[1::2]


def metrics(y, t):
    e = y - t
    mse = e.square().mean((1, 2))
    a, b = diff(y), diff(t)
    denom = b.norm().clamp_min(1e-15)
    return {
        "mse": float(mse.mean()),
        "p95": float(mse.quantile(0.95)),
        "first_7_mse": float(e[:, :, :7].square().mean()),
        "prefix_rmse": float(e.cumsum(1).square().mean().sqrt()),
        "end_rmse": float(e.sum(1).square().mean().sqrt()),
        "delta_rel": float((a - b).norm() / denom),
        "delta_gain": float(a.norm() / denom),
        "delta_cos": float((a * b).sum() / (denom * a.norm()).clamp_min(1e-15)),
        "swap_mse": float(
            (y - t.view(-1, 2, 50, 32).flip(1).reshape_as(t)).square().mean()
        ),
    }


def save(name, x):
    torch.save(
        {k: [tuple(t.cpu() for t in pair) for pair in v] for k, v in x.items()},
        f"heads/{name}.pt",
    )


def infer(m, kv, models, base=False):
    out = {}

    def add(name, value):
        out.setdefault(name, []).append(value.cpu())

    for j, (x, k) in enumerate(batches(kv, schedule("test", 4), 99001)):
        if base:
            _, t = m.trace(x, k)
            if j == 0:
                torch.testing.assert_close(m.sample(x, k, 10), t, rtol=0, atol=0)
            add("teacher", t)
            add("two", m.sample(x, k, 2))
            add("five", m.sample(x, k, 5))
            if j % 3 == 0:
                print("test", j, flush=True)
        for name, w in models.items():
            add(name, m.two(x, k, w)[1])
    return {k: torch.cat(v) for k, v in out.items()}


def timing(m, kv, w):
    k = kv[:, :, 24:25].contiguous()
    x = torch.randn(
        1,
        50,
        32,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(49),
    )
    methods = {
        "ten": lambda: m.sample(x, k, 10),
        "five": lambda: m.sample(x, k, 5),
        "two": lambda: m.sample(x, k, 2),
        "student": lambda: m.two(x, k, w)[1],
    }
    times = {key: [] for key in methods}
    keys = list(methods)
    for i in range(-4, 32):
        for key in keys[i % 4 :] + keys[: i % 4]:
            torch.cuda.synchronize()
            t = time.perf_counter_ns()
            methods[key]()
            torch.cuda.synchronize()
            if i >= 0:
                times[key].append((time.perf_counter_ns() - t) / 1e6)
    return {
        k: {
            "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)),
            "samples": v,
        }
        for k, v in times.items()
    }


def report(pred):
    ids = torch.tensor(schedule("test", 4))
    mask = {"all": ids >= 0, "quest": ids < 48, "pen": ids >= 48}
    res = {}
    for group, idx in mask.items():
        t = pred["teacher"][idx]
        res[group] = {"teacher_change_mse": float(diff(t).square().mean()), "n": len(t)}
        for name, arr in pred.items():
            if name != "teacher":
                res[group][name] = metrics(arr[idx], t)
    return res


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    m = ReadoutExpert(read_weights(), torch.bfloat16)
    m.head = None
    kv = torch.load("prefix.pt", map_location="cpu", weights_only=True).cuda()
    assert kv.shape == (18, 2, 97, 1, 401, 256)
    assert set(schedule("train", 3)).isdisjoint(schedule("test", 4))
    pred = infer(m, kv, {}, base=True)
    doc = {
        "revision": REV,
        "train_pairs_per_seed": 72,
        "test_pairs": 96,
        "test_seed": 99001,
        "train_seeds": SEEDS,
    }
    print("base", report(pred)["all"], flush=True)
    for seed in SEEDS:
        models = {}
        for condition in ["real", "gray", "random"]:
            models.update(train(m, kv, seed, condition))
            print(
                "fit", seed, condition, round(time.monotonic() - start, 2), flush=True
            )
        save(seed, models)
        out = infer(m, kv, models)
        pred.update({f"{k}_{seed}": v for k, v in out.items()})
        doc["metrics"] = report(pred)
        for name in out:
            x = doc["metrics"]["all"][f"{name}_{seed}"]
            print(
                seed,
                name,
                *[
                    round(x[k], 6)
                    for k in ("mse", "prefix_rmse", "delta_rel", "delta_cos")
                ],
            )
        torch.save(pred, "predictions.pt")
        Path("results/visual.json").write_text(
            json.dumps(doc, indent=2, allow_nan=False)
        )
        if seed == SEEDS[0]:
            doc["timing_ms"] = timing(m, kv, models["point"])
    doc["elapsed_s"] = time.monotonic() - start
    doc["peak_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    Path("results/visual.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    print("done", doc["elapsed_s"], doc["peak_MiB"])


if __name__ == "__main__":
    main()
