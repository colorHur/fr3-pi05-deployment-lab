"""Sanity checks for the saved visual experiment. No GPU needed."""

import json
from pathlib import Path

import torch

from visual import SEEDS


def main():
    p = json.loads(Path("results/prefix.json").read_text())
    assert p["valid_prefix_tokens"] == 401 and len(p["prompt_token_ids"]) == 145
    assert max(p["first_block_rel_l2_k_v_x"]) < 1e-4
    assert p["duplicate_rel_l2"] < 0.002
    r = json.loads(Path("results/visual.json").read_text())
    assert r["train_seeds"] == SEEDS and r["test_seed"] not in SEEDS
    assert r["metrics"]["all"]["n"] == 192
    assert all(len(row["samples"]) == 32 for row in r["timing_ms"].values())
    replay = json.loads(Path("results/replay.json").read_text())
    assert replay["exact_checks"] == 24 and len(replay["indices"]) == 8
    for record in replay["timings"].values():
        ms = torch.tensor(record["raw_ms"], dtype=torch.float64)
        assert len(ms) == 36 and (ms > 0).all()
        for q in [50, 95]:
            assert abs(float(ms.quantile(q / 100)) - record[f"p{q}"]) < 1e-9
    names = {"point", "path", "pair", "forced", "random", "gray"}
    for seed in SEEDS:
        saved = torch.load(f"heads/{seed}.pt", map_location="cpu", weights_only=True)
        assert set(saved) == names
        for heads in saved.values():
            assert len(heads) == 2
            for w, b in heads:
                assert w.shape == (32, 1024) and b.shape == (32,)
                assert torch.isfinite(w).all() and torch.isfinite(b).all()
        for a, b in zip(saved["point"][0], saved["forced"][0], strict=True):
            assert torch.equal(a, b)
    print("Validated 3 seeds, 18 head pairs, frame repeat and first-layer checks.")


if __name__ == "__main__":
    main()
