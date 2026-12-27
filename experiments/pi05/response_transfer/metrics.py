"""Offline CPU analysis. Never pool unlike domains or use frame count as trial count."""

import torch

from distill import SEEDS, SOURCES, SPECS, jsonwrite, read
from evaluate import TARGETS

CHANNELS = {"all": (50, 32), "front6": (6, 32), "first7": (50, 7)}


def patterns(sim):
    a, b, v = ("pick", "put", "pick") if sim else ("open", "close", "put")
    keys = {
        "language": [f"clean_{a}", f"clean_{b}"],
        "vision": [f"clean_{v}", f"roi_{v}"],
        "background": [f"clean_{v}", f"bg_{v}"],
        "place": ["clean_put", "clean_place"],
        "pick": ["clean_put", "clean_pick"],
        "shut": ["clean_close", "clean_shut"],
        "open_close": ["clean_open", "clean_close"],
    }
    for region, key in [("roi", "interaction"), ("bg", "background_interaction")]:
        keys[key] = keys["language"] + [f"{region}_{a}", f"{region}_{b}"]
    return keys


def contrast(rows, keys):
    a, b, *rest = [rows[k] for k in keys]
    return a - b if not rest else (a - b) - (rest[0] - rest[1])


def get(name, src):
    if name in ["teacher", "two", "five"]:
        return [name]
    return [f"{src}/{name}/{s}" for s in SEEDS]


def diagnostics(t, p, is_mse):
    # [seed, condition, replicate, frame, action, channel]
    err = p - t
    axes = (1, 2, 4, 5)
    e = err.square().mean(axes)
    rms = t.square().mean().sqrt()
    n = p.flatten(1).norm(dim=1)
    values = e.mean(1) if is_mse else e.mean(1).sqrt() / rms
    result = {
        "value": float(values.mean()),
        "seeds": values.tolist(),
        "frame_sq": e.mean(0).tolist(),
    }
    if not is_mse:
        result.update(
            teacher_rms=float(rms),
            gain=float((n / t.norm()).mean()),
            cosine=float(((p * t).flatten(1).sum(1) / (n * t.norm())).mean()),
        )
    return result


def summarize(d, target, src, specs=SPECS):
    methods = ["two", "five", *specs]
    keys = patterns(target == "sim")
    core = ("put", "pick", "place") if target == "sim" else ("put", "open", "close")
    condition_sets = {
        "core": [f"{x}_{y}" for x in ["clean", "roi"] for y in core],
        "all12": list(d),
        "put_clean": ["clean_put"],
        "pick_clean": ["clean_pick"],
    }
    out = {k: {} for k in CHANNELS}
    for method in ["teacher", *methods]:
        rows = {
            k: torch.stack([vals[s] for s in get(method, src)]).double()
            for k, vals in d.items()
        }
        pool = {k: contrast(rows, v).unsqueeze(1) for k, v in keys.items()}
        pool.update(
            {k: torch.stack([rows[i] for i in v], 1) for k, v in condition_sets.items()}
        )
        if method == "teacher":
            teacher = pool
            continue
        for span, (h, c) in CHANNELS.items():
            for name, p in pool.items():
                r = diagnostics(
                    teacher[name][..., :h, :c], p[..., :h, :c], name in condition_sets
                )
                out[span].setdefault(name, {})[method] = r
    for span in out.values():
        for row in span.values():
            b = row["point"]
            for m, r in row.items():
                r["reduction_pct"] = 100 * (1 - r["value"] / b["value"])
                r["frame_wins"] = sum(
                    a < y for a, y in zip(r["frame_sq"], b["frame_sq"], strict=True)
                )
                if m in specs:
                    r["paired_seed_pct"] = [
                        100 * (1 - a / y)
                        for a, y in zip(r["seeds"], b["seeds"], strict=True)
                    ]
    return out


def run(target):
    d = read(f"outputs/{target}-pred.pt")
    assert len(d) == 12
    result = {}
    for src in SOURCES:
        score = summarize(d, target, src)
        result[src] = score
        print(
            src,
            "->",
            target,
            "language,vision,interaction,core,background,place,shut,pick,all12",
        )
        for m in SPECS:
            print(
                m,
                *[
                    round(score["all"][k][m]["reduction_pct"], 2)
                    for k in [
                        "language",
                        "vision",
                        "interaction",
                        "core",
                        "background",
                        "place",
                        "shut",
                        "pick",
                        "all12",
                    ]
                ],
            )
    jsonwrite(f"outputs/{target}-metrics.json", result)
    return result


def main():
    data = {t: run(t) for t in TARGETS}
    gap = {}
    for target, other in [("quest", "pen"), ("pen", "quest")]:
        gap[target] = {
            k: {
                m: 100
                * (data[target][other]["all"][k][m]["value"] / row[m]["value"] - 1)
                for m in SPECS
            }
            for k, row in data[target][target]["all"].items()
        }
    jsonwrite("outputs/gaps.json", gap)


if __name__ == "__main__":
    main()
