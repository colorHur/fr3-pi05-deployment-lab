"""Compress two five-step flows into two affine readouts of the frozen action expert."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from expert import REV, Expert, read_weights, synthetic
from mixed import fit as fit_corrector


class ReadoutExpert(Expert):
    """Expose the pre-projection activations without changing the teacher computation."""

    def proj(self, x, k):
        if k == "action_out_proj":
            self.last = x
            if self.head is not None:
                return F.linear(x, *self.head)
        return super().proj(x, k)

    def advance(self, x, kv, i, steps, head=None):
        if steps not in self.cache:
            self.cache[steps] = [self.modulation(j, steps) for j in range(steps)]
        self.head = head
        v = self.velocity(x, kv, self.cache[steps][i], True)
        self.head = None
        return x - v / steps, self.last

    def trace(self, x, kv):
        for i in range(10):
            x, _ = self.advance(x, kv, i, 10)
            if i == 4:
                mid = x
        return mid, x

    def two(self, x, kv, heads=(None, None)):
        mid, _ = self.advance(x, kv, 0, 2, heads[0])
        out, _ = self.advance(mid, kv, 1, 2, heads[1])
        return mid, out


def residual_fit(features, errors, ridge=0.01):
    """Fit residual velocity with an unpenalized intercept and relative L2 penalty."""
    h = features.flatten(0, 1).double()
    r = errors.flatten(0, 1).double()
    mu, nu = h.mean(0), r.mean(0)
    h = h - mu
    a = h.T @ h
    lam = ridge * a.diagonal().mean().clamp_min(1e-12)
    a.diagonal().add_(lam)
    w = torch.linalg.solve(a, h.T @ (r - nu))
    return w.T, nu - mu @ w


def fit(model, rows):
    h, err = [torch.cat(v) for v in zip(*rows)]
    dw, db = residual_fit(h, err)
    base = model.w
    return tuple(
        (base["action_out_proj." + k].double() + delta).to(model.dtype)
        for k, delta in [("weight", dw), ("bias", db)]
    )


def batch(seed, p):
    x, k = synthetic(seed, 8, 576)
    return x, k[..., :p, :].bfloat16().contiguous()


def train(model, seed):
    rows, teacher_rows, targets = [], [], []
    pairs = []
    for i in range(18):
        p = 64 if i < 9 else 576
        x, kv = batch(seed + i, p)
        mid, y = model.trace(x, kv)
        naive, h = model.advance(x, kv, 0, 2)
        # x_next = x - v/2, so the required change in v is 2*(naive-target).
        rows.append((h, 2 * (naive - mid)))
        naive2, h2 = model.advance(mid, kv, 1, 2)
        teacher_rows.append((h2, 2 * (naive2 - y)))
        targets.append((p, y))
        short, _ = model.advance(naive, kv, 1, 2)
        pairs.append(torch.stack((x, short, y)))
    first = fit(model, rows)
    second_teacher = fit(model, teacher_rows)
    student_rows = []
    for i, (p, y) in enumerate(targets):
        x, kv = batch(seed + i, p)
        mid, _ = model.advance(x, kv, 0, 2, first)
        naive, h = model.advance(mid, kv, 1, 2)
        student_rows.append((h, 2 * (naive - y)))
    second_student = fit(model, student_rows)
    with torch.enable_grad():
        cue = torch.ones(144, 1, 1, device="cuda")
        cue[:72] = -1
        corrector = fit_corrector(torch.cat(pairs, dim=1), cue, True)
    return (first, second_teacher, second_student), corrector


def test_inputs(model):
    cases = []
    for p in (64, 320, 576):
        for seed in range(94000, 94006):
            x, kv = batch(seed, p)
            mid, y = model.trace(x, kv)
            if seed == 94000:
                torch.testing.assert_close(y, model.sample(x, kv, 10), rtol=0, atol=0)
            naive = model.sample(x, kv, 2)
            five = model.sample(x, kv, 5)
            cases.append((p, seed, y, naive, five, mid))
    return cases


def measure(model, cases, heads, corrector):
    errors = {}
    for p, seed, y, naive, five, mid in cases:
        x, kv = batch(seed, p)
        first, forced, rolled = heads
        z, _ = model.advance(x, kv, 0, 2, first)
        features = torch.cat(
            (x, naive, x.new_full((*x.shape[:2], 1), (p - 320) / 256)), -1
        )
        results = {
            "two": naive,
            "five": five,
            "post_mlp": naive + corrector.f(features),
        }
        for key, head in [
            ("first_only", None),
            ("teacher_mid", forced),
            ("student_mid", rolled),
        ]:
            results[key], _ = model.advance(z, kv, 1, 2, head)
        # Probe the same second-stage readouts with the oracle midpoint, for diagnosis only.
        for key, head in [("oracle_forced", forced), ("oracle_rolled", rolled)]:
            results[key], _ = model.advance(mid, kv, 1, 2, head)
        group = errors.setdefault(str(p), {})
        for key, v in results.items():
            if not torch.isfinite(v).all():
                raise ValueError("invalid prediction")
            group.setdefault(key, []).extend(
                (v - y).square().mean((1, 2)).cpu().tolist()
            )
    return errors


def timing(model, heads):
    first, _, second = heads
    x, k = synthetic(86000, 1, 576)
    k = k.bfloat16()

    def call(mode):
        if mode == "ten":
            return model.sample(x, k, 10)
        if mode == "five":
            return model.sample(x, k, 5)
        return model.two(x, k, (first, second) if mode == "student" else (None, None))[
            1
        ]

    modes = ["ten", "five", "two", "student"]
    times = {k: [] for k in modes}
    for key in modes:
        for _ in range(3):
            call(key)
    torch.cuda.synchronize()
    for i in range(24):
        for key in modes[i % 4 :] + modes[: i % 4]:
            t = time.perf_counter_ns()
            call(key)
            torch.cuda.synchronize()
            times[key].append((time.perf_counter_ns() - t) / 1e6)
    return times


@torch.no_grad()
def run(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = ReadoutExpert(read_weights(), torch.bfloat16)
    model.head = None
    cases = test_inputs(model)
    print("paired references ready", flush=True)
    evidence = {
        "revision": REV,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "train_blocks": 144,
        "test_blocks_per_length": 48,
        "heads": {},
        "seeds": [71000, 72000, 73000],
    }
    for seed in evidence["seeds"]:
        heads, corrector = train(model, seed)
        torch.save(
            [tuple(t.cpu() for t in pair) for pair in heads], out / f"heads-{seed}.pt"
        )
        values = measure(model, cases, heads, corrector)
        evidence["heads"][str(seed)] = values
        for p, group in values.items():
            print(
                seed,
                p,
                {k: round(float(np.mean(v)), 6) for k, v in group.items()},
                flush=True,
            )
        if seed == evidence["seeds"][0]:
            evidence["timing_ms"] = timing(model, heads)
            print(
                {
                    k: np.percentile(v, [50, 95]).tolist()
                    for k, v in evidence["timing_ms"].items()
                },
                flush=True,
            )
        (out / "heads.json").write_text(
            json.dumps(evidence, allow_nan=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
