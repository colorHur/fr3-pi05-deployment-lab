"""Evaluate frozen readouts on held-out middle blocks. Change one factor at a time."""

import json
import time
from pathlib import Path

import torch

from expert import read_weights
from readout import ReadoutExpert
from train_prefix import SPECS
from visual import SEEDS


def shared_noise():
    # Four independent noise replicates for each frame pair. Identical across interventions.
    z = torch.randn((4, 2, 4, 50, 32), generator=torch.Generator().manual_seed(99002))
    return z.repeat(1, 1, 2, 1, 1).reshape(4, 16, 50, 32)


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    m = ReadoutExpert(read_weights(), torch.bfloat16)
    m.head = None
    kv = torch.load("probe.pt", map_location="cpu", weights_only=True).cuda()
    assert kv.shape == (18, 2, 200, 1, 401, 256)
    idx = json.loads(Path("results2/conditions.json").read_text())["condition_index"]
    trained = {
        seed: torch.load(f"trained/{seed}.pt", map_location="cuda", weights_only=True)
        for seed in SEEDS
    }
    z = shared_noise().cuda()
    checkpoint = Path("trained/probes.pt")
    saved = {}
    for condition, indices in idx.items():
        variants = (
            list(SPECS) if condition == "clean_put" else ["point", "pair", "front6"]
        )
        out = {}

        def add(name, y, out=out):
            assert torch.isfinite(y).all(), name
            out.setdefault(name, []).append(y.cpu())

        for rep in range(4):
            for start_frame in [0, 8]:
                ix = torch.tensor(indices[start_frame : start_frame + 8], device="cuda")
                k = kv.index_select(2, ix)
                x = z[rep, start_frame : start_frame + 8]
                add("teacher", m.sample(x, k, 10))
                add("two", m.sample(x, k, 2))
                add("five", m.sample(x, k, 5))
                for name in variants:
                    for seed in SEEDS:
                        add(f"{name}_{seed}", m.two(x, k, trained[seed][name])[1])
        saved[condition] = {n: torch.cat(v) for n, v in out.items()}
        if condition.startswith("gray"):
            for y in saved[condition].values():
                y = y.view(4, 2, 8, 50, 32)
                torch.testing.assert_close(y[:, :, :4], y[:, :, 4:], atol=0, rtol=0)
        torch.save(saved, checkpoint)
        print(
            condition,
            round(time.monotonic() - start, 2),
            float(saved[condition]["teacher"].square().mean()),
            flush=True,
        )
    Path("results2/runtime.json").write_text(
        json.dumps(
            {
                "seconds": time.monotonic() - start,
                "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
                "noise_seed": 99002,
                "n_inputs": len(saved) * 64,
                "gray_duplicate_exact": True,
                "n_conditions": len(saved),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
