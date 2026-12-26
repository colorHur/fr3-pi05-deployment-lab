"""Fixed-noise action-expert pilot, local GPU only. No physical commands."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from expert import REV, Expert, read_weights, synthetic


def timer(fn, repeats=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for _ in range(repeats):
        begin = time.perf_counter_ns()
        out = fn()
        torch.cuda.synchronize()
        ms.append((time.perf_counter_ns() - begin) / 1e6)
    if not torch.isfinite(out).all():
        raise RuntimeError("non-finite output")
    return out, {
        "p50_ms": statistics.median(ms),
        "p95_ms": float(np.percentile(ms, 95)),
        "max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "raw_ms": ms,
    }


def compare(pred, target):
    delta = pred.float() - target.float()
    if not delta.isfinite().all():
        raise RuntimeError("non-finite error")
    return {
        "mse": delta.square().mean().item(),
        "mae": delta.abs().mean().item(),
        "max_abs": delta.abs().max().item(),
    }


class Corrector(nn.Module):
    """Distill the missing integration steps into a small residual network."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(64, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 32),
        )
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def forward(self, x, short):
        return short + self.f(torch.cat((x, short), -1))


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(20261226)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.is_available()
    weights = read_weights()
    stats = {
        "revision": REV,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "free_total_mib": [v / 2**20 for v in torch.cuda.mem_get_info()],
        "params": sum(w.numel() for w in weights.values()),
        "tensors": len(weights),
        "prefix": "64 synthetic KV tokens per layer, standard normal",
        "chunk": [50, 32],
        "timing": {},
        "note": "action expert only, synthetic conditioning",
    }

    def save():
        (out / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))

    print(stats)
    x, kv = synthetic(901, 1)
    reference = Expert(weights, torch.float32)
    ref, row = timer(lambda: reference.sample(x, kv, 10, False, False), repeats=10)
    stats["timing"]["fp32_manual_10"] = row
    print("fp32", row["p50_ms"])
    save()
    reference = None
    torch.cuda.empty_cache()
    dtype = torch.bfloat16
    expert = Expert(weights, dtype)
    kv = kv.to(dtype)
    del weights
    for name, n, cached, fast in [
        ("bf16_manual_10", 10, False, False),
        ("bf16_cached_10", 10, True, False),
        ("bf16_sdpa_10", 10, True, True),
        ("bf16_sdpa_5", 5, True, True),
        ("bf16_sdpa_2", 2, True, True),
    ]:
        y, row = timer(
            lambda n=n, cached=cached, fast=fast: expert.sample(x, kv, n, cached, fast)
        )
        if name == "bf16_manual_10":
            manual = y
        row["vs_fp32"] = compare(y, ref)
        row["vs_bf16_manual"] = compare(y, manual)
        if name == "bf16_cached_10" and not torch.equal(y, manual):
            raise ValueError("cached conditions changed arithmetic")
        stats["timing"][name] = row
        print(name, round(row["p50_ms"], 3), row["vs_fp32"])
        save()
    # Use exactly matched noise and synthetic KV for both paths, split by complete inputs.
    all_rows = []
    for i in range(12):
        noise, prefix = synthetic(12000 + i, 16)
        prefix = prefix.to(dtype)
        long = expert.sample(noise, prefix, 10)
        short = expert.sample(noise, prefix, 2)
        mid = expert.sample(noise, prefix, 5)
        all_rows.append(torch.stack((noise, short, mid, long)))
    noise, short, mid, long = torch.cat(all_rows, 1)
    assert torch.isfinite(long).all()
    cut = 144
    np.savez_compressed(
        out / "pairs.npz",
        noise=noise.cpu().numpy(),
        short=short.cpu().numpy(),
        mid=mid.cpu().numpy(),
        long=long.cpu().numpy(),
        train_n=cut,
    )
    student = Corrector().cuda()
    opt = torch.optim.AdamW(student.parameters(), lr=0.002)
    gen = torch.Generator(device="cuda").manual_seed(382)
    curve = []
    start = time.perf_counter()
    for j in range(600):
        idx = torch.randint(cut, (16,), device="cuda", generator=gen)
        loss = (student(noise[idx], short[idx]) - long[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j % 50 == 49:
            curve.append(loss.item())
    torch.cuda.synchronize()
    stats["train_seconds"] = time.perf_counter() - start
    stats["loss_every_50"] = curve
    stats["train_n"] = cut
    stats["heldout_n"] = len(noise) - cut
    stats["student_params"] = sum(w.numel() for w in student.parameters())
    torch.save(
        {k: v.cpu() for k, v in student.state_dict().items()}, out / "correction.pt"
    )
    with torch.no_grad():
        y = long[cut:]
        avg = (long[:cut] - short[:cut]).mean((0, 1))
        fixed = student(noise[cut:], short[cut:])
        tests = {
            "two": short[cut:],
            "two_mean_bias": short[cut:] + avg,
            "five": mid[cut:],
            "two_distilled": fixed,
        }
        stats["heldout_vs_bf16_sdpa_10"] = {k: compare(v, y) for k, v in tests.items()}
        stats["wins_over_two"] = int(
            (
                (fixed - y).square().mean((1, 2))
                < (short[cut:] - y).square().mean((1, 2))
            ).sum()
        )
        _, row = timer(lambda: student(x, expert.sample(x, kv, 2)))
        stats["timing"]["bf16_sdpa_2_distilled"] = row
    save()
    print(stats["heldout_vs_bf16_sdpa_10"], stats["wins_over_two"])
    print("done")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
