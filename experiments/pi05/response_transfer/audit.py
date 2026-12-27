"""Recompute public tables offline. Only Python's standard library is required."""

import json
from math import isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check(actual, expected):
    if not isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError(f"got {actual}, expected {expected}")


def drop(values, baseline):
    return 100 * (1 - fmean(values) / fmean(baseline))


def main():
    summary = load("outputs/stability.json")
    design = load("design.json")
    ids = design["seeds"] + load("outputs/extension.json")["seeds"]
    if ids != summary["seeds"] or len(set(ids)) != 10:
        raise ValueError("unexpected training seeds")
    train = load("results2/conditions.json")["frames"]
    test = load("outputs/bank.json")["sources"]
    for source in ("quest", "pen"):
        seen = {r["frame"] for r in train if r["source"] == source}
        held = set(test[source]["frames"])
        if len(seen) != 8 or len(held) != 8 or seen & held:
            raise ValueError(f"invalid frame split for {source}")

    for pair, expected in zip(design["primary_split"], [(7.46, 6.92), (3.47, 1.64)], strict=True):
        source, target = pair.split("->")
        # JSON is indexed by test video first, then training video.
        rows = summary["metrics"][target][source]
        initial = load(f"outputs/{target}-metrics.json")[source]["all"]
        for metric, methods in rows.items():
            base = methods["point"]["seeds"]
            for name, data in methods.items():
                values = data["seeds"]
                if len(values) != 10:
                    raise ValueError(f"missing seeds for {pair}/{metric}/{name}")
                check(fmean(values), data["mean"])
                for x, y in zip(values[:3], initial[metric][name]["seeds"], strict=True):
                    check(x, y)
                result = drop(values, base)
                check(result, data["pooled_drop"])
                wins = sum(x < y for x, y in zip(values, base, strict=True))
                check(wins, data["wins"])
                if metric == "core" and name in ("vision", "joint"):
                    check(round(result, 2), expected[int(name == "joint")])
                    print(f"{pair:14} {name:6}  MSE {fmean(base):.7f} -> "
                          f"{fmean(values):.7f}  {result:+.2f}%  {wins}/10")
        controls = load(f"outputs/{target}-controls.json")[source]["all"]["core"]
        mismatch = drop(controls["mismatch"]["seeds"], controls["point"]["seeds"])
        check(round(mismatch, 2), -7.32 if source == "quest" else -14.64)
        print(f"{pair:14} mismatch {mismatch:+.2f}% (3 seeds)")

    for source, expected in (("quest", (4.97, -1.31)), ("pen", (1.93, -7.44))):
        sim = load("outputs/sim-metrics.json")[source]["all"]
        for metric, value in zip(("core", "language"), expected, strict=True):
            row = sim[metric]
            result = drop(row["joint"]["seeds"], row["point"]["seeds"])
            check(round(result, 2), value)
            print(f"{source}->sim {metric}: {result:+.2f}% (3 seeds)")

    for split, metrics in load("results2/windows.json").items():
        for key in ("front6_32", "rtc_32", "all_32"):
            row = metrics[key]
            for name in ("pair6", "pair_rtc"):
                result = drop(row[name]["frame_mse"], row["pair"]["frame_mse"])
                check(result, row[name]["drop_pct"])
                print(f"{split:6} {key:10} {name:8} {result:+.2f}%")
    print("OK: frame splits, paired seeds, controls, simulation and windows")


if __name__ == "__main__":
    main()
