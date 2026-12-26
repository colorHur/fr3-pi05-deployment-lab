"""Recompute reported comparisons from public per-frame, timing and trajectory statistics."""

import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent / "results"


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    check(math.isclose(a, b, rel_tol=2e-6, abs_tol=1e-10), f"Mismatch {a} vs {b}")


def percentile(values, fraction):
    values = sorted(values)
    rank = (len(values) - 1) * fraction
    lo = math.floor(rank)
    return values[lo] + (values[math.ceil(rank)] - values[lo]) * (rank - lo)


def audit_visual():
    frames = load("frames")["frames"]
    data = load("frame_mse")
    ids = data["frame_ids"]
    check(len(ids) == len(set(ids)) == 48, "Unexpected test split")
    check(
        set(ids) == {i for i, row in enumerate(frames) if row["split"] == "test"},
        "Test IDs differ",
    )
    for clip in ("quest", "pen"):
        times = [
            [f["seconds"] for f in frames if f["source"] == clip and f["split"] == s]
            for s in ("train", "test")
        ]
        check(
            len(times[0]) == len(times[1]) == 24 and max(times[0]) < min(times[1]), clip
        )
    ref = load("summary")
    record = load("visual")
    seeds = record["train_seeds"]
    check(len(set(seeds)) == 3 and record["test_seed"] not in seeds, "Seed overlap")
    per_frame = {}
    for method in ("two", "five", "gray", "random", "forced", "point", "path", "pair"):
        names = (
            [method] if method in ("two", "five") else [f"{method}_{s}" for s in seeds]
        )
        rows = [data["mse"][key] for key in names]
        for key, row in zip(names, rows, strict=True):
            check(len(row) == 48 and all(math.isfinite(x) and x >= 0 for x in row), key)
            close(fmean(row), record["metrics"]["all"][key]["mse"])
        values = [fmean(t) for t in zip(*rows, strict=True)]
        per_frame[method] = values
        close(fmean(values), ref["all"][method]["mse"])
    for key, row in ref["comparisons"].items():
        a, b = (per_frame[v] for v in key.split("_vs_"))
        change = 1 - fmean(a) / fmean(b)
        wins = sum(x < y for x, y in zip(a, b, strict=True))
        check(wins == row["frames_won_of_48"], key)
        check(
            abs(change - row["relative_mse_decrease"]) < max(1e-6, abs(change) * 1e-6),
            key,
        )
        if key in ("pair_vs_two", "pair_vs_point", "pair_vs_five"):
            print(
                f"{key:16}   MSE ratio {1 - change:.4f}   wins {wins}/48   reduction {change:.2%}"
            )


def audit_timings():
    replay = load("replay")
    check(
        replay["exact_checks"] == 3 * len(replay["indices"]) == 24,
        "Missing replay checks",
    )
    p50 = {}
    for name, row in replay["timings"].items():
        samples = row["raw_ms"]
        check(
            len(samples) == 36 and all(math.isfinite(x) and x > 0 for x in samples),
            name,
        )
        median = percentile(samples, 0.5)
        p95 = percentile(samples, 0.95)
        close(median, row["p50"])
        close(p95, row["p95"])
        p50[name] = median
        print(f"{name:16}   P50 {median:6.2f} ms   P95 {p95:6.2f} ms")
    print(
        f"Graph vs graph, 10 to 2 steps: {p50['teacher_graph'] / p50['pair_graph']:.2f}x"
    )


def audit_trajectory():
    trajectory = load("trajectory")["groups"]
    check(
        trajectory["all"]["n"]
        == trajectory["pen"]["n"] + trajectory["tape"]["n"]
        == 186,
        "Window counts",
    )
    for method, trace in load("stress")["methods"].items():
        for key, field in (
            ("pos_mm", "pos_by_step_mm"),
            ("rot_mrad", "rot_by_step_mrad"),
        ):
            rms = math.sqrt(fmean(x * x for x in trace[field]))
            close(rms, trajectory["all"]["k4_" + method][key]["rmse"])
    codec = load("codec")
    check(codec["reference_fp32_bytes"] == 16 * 7 * 4, "FP32 block size")
    for name, row in codec["variants"].items():
        rank, _, precision = name.split("_")
        k = int(rank[1:])
        size = 16 * 4 + 6 * (
            k * {"fp32": 4, "mixed": 2, "fp16": 2}[precision]
            + 2 * (precision == "mixed")
        )
        check(size == row["bytes"] and row["gripper_bit_mismatches"] == 0, name)
        close(448 / size, row["ratio"])
    item = codec["variants"]["k4_lie_fp16"]
    print(
        f"Payload 448 -> {item['bytes']} B   position {item['pos_mm']['rmse']:.5f} mm   rotation {item['rot_mrad']['rmse']:.5f} mrad"
    )


if __name__ == "__main__":
    audit_visual()
    audit_timings()
    audit_trajectory()
