"""Recompute latency and paired prediction errors using the standard library."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def percentile(values, q):
    """Linear interpolation on sorted values, as in NumPy's default percentile."""
    if (
        not values
        or not 0 <= q <= 1
        or not all(math.isfinite(x) and x >= 0 for x in values)
    ):
        raise ValueError("invalid measurements")
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    return ordered[lo] + (idx - lo) * (ordered[math.ceil(idx)] - ordered[lo])


def check(got, expected, label):
    if not math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError(f"{label} measured {got}, expected {expected}")


def latency(row, name):
    out = []
    for mode in ("eager", "graph"):
        raw = row["raw_ms"][mode]
        if len(raw) != 30 or min(raw) <= 0:
            raise ValueError(f"{name} expected 30 positive timings")
        p = [percentile(raw, q) for q in (0.50, 0.95)]
        for i, value in enumerate(p):
            check(value, row["p50_p95_ms"][mode][i], name)
        out.append(p)
    return out


def summarize(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    summary = []
    for p, file in [(64, "graph.json"), (576, "graph-576.json")]:
        data = read(file)
        for steps in ("10", "2"):
            row = data[steps]
            if (
                row.get("prefix", 64) != p
                or row["correction"] != (steps == "2")
                or row["identical_inputs_checked"] != 5
            ):
                raise ValueError("unexpected graph metadata")
            a, b = latency(row, file)
            summary.append(
                f"KV {p:3} | {steps:>2} steps | eager {a[0]:.2f}/{a[1]:.2f} ms | graph {b[0]:.2f}/{b[1]:.2f} ms | P50 drop {1 - b[0] / a[0]:.2%}"
            )
    d = read("metrics.json")
    for name, row in d["timing"].items():
        for q, key in ((0.50, "p50_ms"), (0.95, "p95_ms")):
            check(percentile(row["raw_ms"], q), row[key], name)
    shift = read("shift.json")
    mixed = read("mixed/report.json")
    pairs = read("paired-mse.json")
    for case in (
        "pilot",
        "shift-64",
        "shift-576",
        "mixed-64",
        "mixed-320",
        "mixed-576",
    ):
        rows = pairs[case]
        prefix = case.split("-")[-1]
        if case == "pilot":
            target = d["heldout_vs_bf16_sdpa_10"]
            keys = {"two", "two_mean_bias", "two_distilled", "five"}
        elif case.startswith("shift"):
            target = shift[prefix]
            keys = {"two", "two_distilled", "five"}
        else:
            target = mixed[prefix]
            keys = {"two", "short_only", "mixed", "mixed_length"}
        if set(rows) != keys:
            raise ValueError(f"{case} unexpected variants")
        base = fmean(rows["two"])
        if base <= 0:
            raise ValueError("invalid two-step baseline")
        for key, values in rows.items():
            if len(values) != 48 or not all(
                math.isfinite(x) and x >= 0 for x in values
            ):
                raise ValueError(f"{case} invalid paired errors")
            mse = fmean(values)
            check(mse, target[key]["mse"], f"{case}/{key}")
            wins = sum(v < b for v, b in zip(values, rows["two"], strict=True))
            if "wins_vs_two" in target[key]:
                check(wins, target[key]["wins_vs_two"], case)
            elif key == "two_distilled":
                check(
                    wins,
                    d["wins_over_two"] if case == "pilot" else target["wins"],
                    case,
                )
            summary.append(
                f"{case:10} | {key:14} | MSE {mse:.6f} | drop {1 - mse / base:7.2%} | wins {wins}/48"
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "folder", nargs="?", type=Path, default=Path(__file__).with_name("results")
    )
    print(*summarize(parser.parse_args().folder), sep="\n")
