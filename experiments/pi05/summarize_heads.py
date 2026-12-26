"""Matched-block summaries. Each block has three fitted models, not three new inputs."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

KEYS = (
    "two",
    "five",
    "post_mlp",
    "first_only",
    "teacher_mid",
    "student_mid",
    "oracle_forced",
    "oracle_rolled",
)


def summarize(d):
    seeds = d["seeds"]
    if len(set(seeds)) != 3 or set(map(str, seeds)) != set(d["heads"]):
        raise ValueError("expected three training sets")
    result = {}
    for p in ("64", "320", "576"):
        rows = [d["heads"][str(s)][p] for s in seeds]
        for row in rows:
            for k in KEYS:
                if len(row[k]) != 48 or not all(
                    math.isfinite(v) and v >= 0 for v in row[k]
                ):
                    raise ValueError(f"invalid {p}/{k}")
            for k in ("two", "five"):
                if row[k] != rows[0][k]:
                    raise ValueError("unpaired baseline")
        per_input = {
            k: [fmean(z) for z in zip(*(r[k] for r in rows), strict=True)] for k in KEYS
        }
        mean = {k: fmean(v) for k, v in per_input.items()}
        wins = {
            k: sum(
                a < b
                for a, b in zip(per_input["student_mid"], per_input[k], strict=True)
            )
            for k in ("two", "five", "teacher_mid", "post_mlp")
        }
        reductions = {k: 1 - mean["student_mid"] / mean[k] for k in wins}
        result[p] = {
            "mse": mean,
            "paired_wins": wins,
            "reduction": reductions,
            "student_by_seed": [fmean(r["student_mid"]) for r in rows],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "data",
        type=Path,
        nargs="?",
        default=Path(__file__).parent / "results/heads.json",
    )
    q = json.loads(parser.parse_args().data.read_text())
    for p, r in summarize(q).items():
        print(p, {k: round(v, 6) for k, v in r["mse"].items()})
        print(
            "wins/48",
            r["paired_wins"],
            "MSE reduction",
            {k: f"{v:.2%}" for k, v in r["reduction"].items()},
        )
    for key, values in q["timing_ms"].items():
        if len(values) != 24 or not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("invalid timing")
        times = sorted(values)
        print(key, "P50 ms", round(fmean(times[11:13]), 2))
