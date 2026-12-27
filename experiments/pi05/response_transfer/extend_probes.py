"""Carry the two schedule-weighted differential heads through the same 15 interventions."""

import json
import time
from pathlib import Path

import torch

from expert import read_weights
from readout import ReadoutExpert
from run_probes import shared_noise
from visual import SEEDS


@torch.no_grad()
def main():
    start = time.monotonic()
    m = ReadoutExpert(read_weights(), torch.bfloat16)
    m.head = None
    kv = torch.load("probe.pt", map_location="cpu", weights_only=True).cuda()
    index = json.loads(Path("results2/conditions.json").read_text())["condition_index"]
    heads = {
        s: torch.load(f"trained/{s}.pt", map_location="cuda", weights_only=True)
        for s in SEEDS
    }
    z = shared_noise().cuda()
    saved = torch.load("trained/probes.pt", weights_only=True, map_location="cpu")
    for condition, ids in index.items():
        group = saved[condition]
        for name in ("pair6", "pair_rtc"):
            for seed in SEEDS:
                key = f"{name}_{seed}"
                ys = []
                for x in z:
                    for j in (0, 8):
                        k = kv.index_select(
                            2, torch.tensor(ids[j : j + 8], device="cuda")
                        )
                        ys.append(m.two(x[j : j + 8], k, heads[seed][name])[1].cpu())
                y = torch.cat(ys)
                assert torch.isfinite(y).all()
                if condition == "clean_put":
                    torch.testing.assert_close(y, group[key], rtol=0, atol=0)
                if condition.startswith("gray"):
                    v = y.view(4, 2, 8, 50, 32)
                    torch.testing.assert_close(v[:, :, :4], v[:, :, 4:], rtol=0, atol=0)
                group[key] = y
        print(condition, round(time.monotonic() - start, 1), flush=True)
    torch.save(saved, "trained/probes-full.pt")
    Path("results2/extension.json").write_text(
        json.dumps(
            {
                "seconds": time.monotonic() - start,
                "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
                "verified_clean_put_exact": True,
            }
        )
    )


if __name__ == "__main__":
    main()
