"""Recompute the public tables with Python 3.10+ and no model dependencies."""

import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "evidence"


def read(stem):
    with (ROOT / (stem + ".json")).open(encoding="utf8") as f:
        return json.load(f)


def quantile(values, q):
    data = sorted(values)
    pos = (len(data) - 1) * q
    a, b = math.floor(pos), math.ceil(pos)
    return data[a] + (pos - a) * (data[b] - data[a])


def compare(a, b):
    """B relative to A. Reuse A once for each training seed if A is the baseline."""
    assert len(a) == len(b)
    wins = sum(x[0] < y[0] for x, y in zip(a, b))
    losses = sum(x[0] > y[0] for x, y in zip(a, b))
    both = [(x[1], y[1]) for x, y in zip(a, b) if x[0] and y[0]]
    return {
        "gain": wins,
        "loss": losses,
        "common": len(both),
        "mean_steps": [round(mean(c), 3) for c in zip(*both)],
        "pp": round(100 * (wins - losses) / len(a), 3),
    }


def rollouts(stem):
    d = read(stem)
    arms = d["arms"]
    if stem == "distill":
        groups = {a: [i] for i, a in enumerate(arms)}
    else:
        groups = {
            a: [i for i, v in enumerate(arms) if v.split("-")[0] == a]
            for a in ["base", "expert", "joint"]
        }
    sizes = {"heldout": 15, "adapted": 15, "distill": 20}
    assert len(d["tasks"]) == 3
    summaries = {}
    for task, episodes in d["tasks"].items():
        assert len(episodes) == sizes[stem]
        for run in episodes.values():
            assert len(run) == len(arms)
            for row in run:
                ok, n = row[:2]
                lim = {"soup": 280, "drawer": 300, "bowl": 220}.get(task, 300)
                assert ok in (0, 1) and 0 < n <= lim and (ok == 1 or n == lim)
    for task in [*d["tasks"], "all"]:
        blocks = [
            runs
            for k, episodes in d["tasks"].items()
            if task in (k, "all")
            for runs in episodes.values()
        ]
        results = {
            a: [row[i] for row in blocks for i in ids] for a, ids in groups.items()
        }
        out = {a: [sum(x[0] for x in rs), len(rs)] for a, rs in results.items()}
        out["individual"] = {
            a: sum(r[i][0] for r in blocks) for i, a in enumerate(arms)
        }
        if stem != "distill":
            for a in ["expert", "joint"]:
                out[a + "_vs_base"] = compare(
                    [x for x in results["base"] for _ in range(3)], results[a]
                )
            out["joint_vs_expert"] = compare(results["expert"], results["joint"])
        else:
            out["student_vs_two"] = compare(results["two"], results["student"])
        summaries[task] = out
    if stem == "adapted":
        summaries["triples"] = {
            a: sum(
                all(task[idx][i][0] for task in d["tasks"].values())
                for i in ids
                for idx in next(iter(d["tasks"].values()))
            )
            for a, ids in groups.items()
        }
    return summaries


def latencies(stem="latency"):
    data = read(stem)
    if stem == "scene_latency":
        assert all(r[3] == r[4] for r in data["rows"])

    assert len(data["rows"]) == 36
    assert len(set((r[0], r[1]) for r in data["rows"])) == 36
    out = {}
    for i, label in enumerate(data["labels"]):
        samples = [r[2][i] for r in data["rows"]]
        assert all(abs(sum(r[:3]) - r[3]) < 0.001 and min(r) > 0 for r in samples)
        out[label] = {
            k: [round(quantile(v, q), 4) for q in [0.5, 0.95]]
            for k, v in zip(data["fields"], zip(*samples))
        }
    return out


def check_outputs():
    data = read("checks")
    latency = read("latency")
    assert data["labels"] == latency["labels"]
    assert len(data["rows"]) == 36
    assert len({row[2] for row in data["rows"]}) == 9
    for h, timing in zip(data["rows"], latency["rows"], strict=True):
        assert h[:2] == timing[:2] and h[3] == 71000 + h[1]
        lookup = dict(zip(data["labels"], h[4:], strict=True))
        assert (
            len({lookup[k] for k in ["joint", "control", "resident", "stream", "fast"]})
            == 1
        )
        assert (
            len({lookup[k] for k in ["joint_merged", "resident_merged", "fast_merged"]})
            == 1
        )
    return {
        "matching_unmerged": len(data["rows"]),
        "matching_merged": len(data["rows"]),
    }


def drift():
    data = read("merge_drift")["rows"]
    out = {}
    for kind in ["expert", "joint"]:
        d = [r for r in data if r[0] == kind]
        assert len(d) == 36
        out[kind] = {
            "equal": sum(r[3] for r in d),
            "rmse": math.sqrt(mean(r[4] for r in d)),
            "max_abs": max(r[5] for r in d),
            "gripper_flips": sum(r[6] for r in d),
            "first_five_rmse": math.sqrt(mean(r[7] for r in d)),
        }
    return out


def merged_episodes():
    data = read("merged_episodes")
    d = read("adapted")
    j = d["arms"].index(data["arm"])
    rows = data["rows"]
    assert len(rows) == len({(r[0], r[1]) for r in rows}) == 45
    for k, i, b, a, n, m, *_ in rows:
        assert d["tasks"][k][str(i)][j][:2] == [b, n]
        assert 0 < m <= 300 and (a or m == 300)
    return compare([(r[2], r[4]) for r in rows], [(r[3], r[5]) for r in rows])


def cabinet_case():
    d = read("cabinet_probe")
    row = next(r for r in read("merged_episodes")["rows"] if r[:2] == ["cabinet", 21])
    assert [r["success"] for r in d["paired"]] == row[2:4]
    assert [r["steps"] for r in d["paired"]] == row[4:6]
    out = {}
    for k in ("paired", "batch_one"):
        assert [r["merged"] for r in d[k]] == [False, True]
        stats = []
        for r in d[k]:
            h = r["height_m"]
            assert all(math.isfinite(v) for v in h) and len(h) == r["steps"]
            assert r["success"] or r["steps"] == 300
            if k == "batch_one":
                assert r["graph_checks"] == math.ceil(r["steps"] / 5)
            stats.append(
                [
                    r["success"],
                    r["steps"],
                    round(1000 * (max(h) - h[0]), 2),
                    round(1000 * (h[-1] - h[0]), 2),
                ]
            )
        out[k] = stats
    return out


def summary():
    return {
        **{
            s: rollouts(s)
            for s in ["adapted", "heldout", "distill"]
            if s != "distill" or (ROOT / "distill.json").exists()
        },
        "latency": latencies(),
        "scene_latency": latencies("scene_latency"),
        "merge": drift(),
        "output_checks": check_outputs(),
        "merged_episodes": merged_episodes(),
        "cabinet_case_ok_steps_max_lift_mm_final_lift_mm": cabinet_case(),
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2:
        ROOT = Path(sys.argv[1]).resolve()
    print(json.dumps(summary(), indent=2, ensure_ascii=False))
