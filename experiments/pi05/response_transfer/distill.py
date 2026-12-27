"""Fit per-video paired readouts from the frozen base. Test banks never enter training."""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from expert import read_weights
from readout import ReadoutExpert

SEEDS = (81001, 81002, 81003)
SOURCES = ("quest", "pen")
TRAIN = [
    "clean_put",
    "clean_open",
    "clean_close",
    "drawer_put",
    "drawer_open",
    "drawer_close",
]
SPECS = {
    "point": (0, 0, 0),
    "language": (1, 0, 0),
    "vision": (0, 1, 0),
    "lv": (1, 1, 0),
    "joint": (1, 1, 1),
    "strong": (4, 4, 4),
}
TRAIN_REPS = 2


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def jsonread(path):
    return json.loads(Path(path).read_text())


def jsonwrite(path, x):
    Path(path).write_text(json.dumps(x, indent=2, allow_nan=False))


def model():
    torch.backends.cuda.matmul.allow_tf32 = False
    m = ReadoutExpert(read_weights(), torch.bfloat16)
    m.head = None
    return m


def indices(source):
    doc = jsonread("results2/conditions.json")
    positions = [i for i, r in enumerate(doc["frames"]) if r["source"] == source]
    assert len(positions) == 8
    selected = [doc["condition_index"][name][i] for name in TRAIN for i in positions]
    assert len(set(selected)) == 48
    return selected


def noise(seed, reps):
    return torch.randn((reps, 8, 50, 32), generator=torch.Generator().manual_seed(seed))


def differences(z):
    # condition axis has 6 elements. All other axes align, including frame and noise.
    l = torch.stack((z[1] - z[2], z[4] - z[5]))
    v = z[:3] - z[3:]
    return l, v, (l[0] - l[1]).unsqueeze(0)


def response_rows(z, mode):
    if mode != "mismatch":
        return z
    # Keep paired (hidden, target) rows intact, but offset masked frame/noise within replicate.
    x = z.reshape(6, TRAIN_REPS, 8, 50, -1)
    return torch.cat([x[:3], x[3:].roll(1, dims=2)]).reshape_as(z)


def solve(h, r, spec, mode="standard"):
    # Mean point error + weighted means for 2 language, 3 visual and 1 mixed contrast.
    a, b = h.double(), r.double()
    mu, nu = a.mean((0, 1)), b.mean((0, 1))
    a, b = a - mu, b - nu
    n = a.size(-1)
    lam = 0.01 * a.square().sum() / n
    z = torch.cat([a, torch.ones_like(a[:, :, :1]), b], -1).reshape(
        6, -1, n + 1 + b.size(-1)
    )
    g = z.flatten(0, 1)
    gram = g.T @ g
    for w, d in zip(spec, differences(response_rows(z, mode)), strict=True):
        if w:
            u = d.flatten(0, 1)
            gram.addmm_(u.T, u, alpha=w * 6 / len(d))
    if mode == "trace":
        lam = 0.01 * gram.diagonal()[:n].sum() / n
    gram.diagonal()[:n].add_(lam)
    coef = torch.linalg.solve(gram[: n + 1, : n + 1], gram[: n + 1, n + 1 :])
    return coef[:-1].T, coef[-1] + nu - mu @ coef[:-1]


def fit(m, h, r, spec, mode):
    dw, db = solve(h.cpu(), r.cpu(), spec, mode)
    return tuple(
        (m.w["action_out_proj." + key].cpu().double() + x).to("cuda", m.dtype)
        for key, x in [("weight", dw), ("bias", db)]
    )


def apply_head(x, h, w):
    return x - F.linear(h, *w).float() / 2


def sample_rows(kv, z):
    for k in kv.split(8, dim=2):
        for x in z:
            yield x, k


def train(m, kv, seed, specs=SPECS):
    z = noise(seed, TRAIN_REPS).cuda()
    rows = []
    for x, k in sample_rows(kv, z):
        mid, y = m.trace(x, k)
        u, h = m.advance(x, k, 0, 2)
        rows.append((x, h, 2 * (u - mid), y))
    x0, h1, r1, target = [torch.cat(v) for v in zip(*rows, strict=True)]
    result = {}
    for name, weights in specs.items():
        w1 = fit(m, h1, r1, weights, name)
        mid = apply_head(x0, h1, w1)
        if name == "point":
            check, _ = m.advance(x0[:8], kv[:, :, :8], 0, 2, w1)
            torch.testing.assert_close(check, mid[:8], rtol=0, atol=0)
        second = [
            m.advance(x, k, 1, 2)
            for x, (_, k) in zip(mid.split(8), sample_rows(kv, z), strict=True)
        ]
        u, h2 = [torch.cat(v) for v in zip(*second, strict=True)]
        w2 = fit(m, h2, 2 * (u - target), weights, name)
        result[name] = [tuple(t.cpu() for t in hw) for hw in (w1, w2)]
    return result


@torch.no_grad()
def main():
    t = time.monotonic()
    m = model()
    bank = read("probe.pt")
    meta = {
        "specs": SPECS,
        "seed": SEEDS,
        "conditions": TRAIN,
        "reps": TRAIN_REPS,
        "indices": {},
        "base_only": True,
    }
    for source in SOURCES:
        ids = indices(source)
        meta["indices"][source] = ids
        kv = bank.index_select(2, torch.tensor(ids)).cuda()
        for seed in SEEDS:
            heads = train(m, kv, seed)
            torch.save(heads, f"models/{source}-{seed}.pt")
            print(source, seed, round(time.monotonic() - t, 2), flush=True)
        del kv
    meta.update(
        seconds=time.monotonic() - t, peak_mib=torch.cuda.max_memory_allocated() / 2**20
    )
    jsonwrite("outputs/train.json", meta)


if __name__ == "__main__":
    main()
