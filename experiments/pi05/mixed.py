"""Follow-up: match training budget, hold out new seeds and the 320-token length."""

import json
from pathlib import Path

import numpy as np
import torch

from experiment import Corrector, compare
from expert import Expert, read_weights, synthetic


def generate(model, seed, n, p):
    x, k = synthetic(seed, n, 576)
    k = k[..., :p, :].bfloat16().contiguous()
    return torch.stack([x, model.sample(x, k, 2), model.sample(x, k, 10)])


def fit(inputs, p, condition):
    # Use a matched 65th channel. Zero disables the length cue with identical initialization.
    torch.manual_seed(314)
    net = Corrector()
    net.f[0] = torch.nn.Linear(65, 128)
    net = net.cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    gen = torch.Generator(device="cuda").manual_seed(382)
    x, s, y = inputs
    feat = torch.cat([x, s, p.expand(-1, 50, 1) * int(condition)], -1)
    for _ in range(600):
        idx = torch.randint(len(x), (16,), device="cuda", generator=gen)
        loss = (s[idx] + net.f(feat[idx]) - y[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def run(out):
    model = Expert(read_weights(), torch.bfloat16)
    out.mkdir(exist_ok=False)
    base = torch.cat([generate(model, 44000 + i, 8, 64) for i in range(18)], 1)
    mix = base.clone()
    for i in range(9):
        mix[:, 8 * i : 8 * i + 8] = generate(model, 44000 + i, 8, 576)
    cue = torch.ones(144, 1, 1, device="cuda")
    cue[72:] = -1
    nets = {
        "short_only": fit(base, cue, False),
        "mixed": fit(mix, cue, False),
        "mixed_length": fit(mix, cue, True),
    }
    for key, net in nets.items():
        torch.save(net.cpu().state_dict(), out / f"{key}.pt")
        net.cuda()
    report = {}
    for p in [64, 320, 576]:
        x, s, y = torch.cat([generate(model, 55100 + i, 8, p) for i in range(6)], 1)
        pred = {"two": s}
        with torch.no_grad():
            for key, net in nets.items():
                length = (p - 320) / 256 if key == "mixed_length" else 0
                a = torch.cat((x, s, x.new_full((len(x), 50, 1), length)), -1)
                pred[key] = s + net.f(a)
        row = {}
        for key, v in pred.items():
            row[key] = compare(v, y)
            row[key]["wins_vs_two"] = int(
                ((v - y).square().mean((1, 2)) < (s - y).square().mean((1, 2))).sum()
            )
        report[p] = row
        print(p, {k: round(v["mse"], 6) for k, v in row.items()}, flush=True)
        np.savez_compressed(
            out / f"test-{p}.npz",
            teacher=y.cpu().numpy(),
            noise=x.cpu().numpy(),
            **{k: v.cpu().numpy() for k, v in pred.items()},
        )
        (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
