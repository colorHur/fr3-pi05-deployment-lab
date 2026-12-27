"""CPU-only paired statistics. All units refer to internal action coordinates."""

import json
from pathlib import Path

import torch

from train_prefix import SPECS
from visual import SEEDS


def read(name):
    return torch.load("trained/" + name + ".pt", map_location="cpu", weights_only=True)


def write(name, x):
    Path("results2/" + name + ".json").write_text(
        json.dumps(x, indent=2, allow_nan=False) + "\n"
    )


SPANS = {
    "first": [0, 1],
    "front6": [0, 6],
    "front16": [0, 16],
    "skip10_6": [10, 16],
    "rtc": [10, 32],
    "tail": [32, 50],
    "all": [0, 50],
}


# Baselines have one common prediction and never count as three independent experiments.
def predictions(d, name):
    if name in d:
        return d[name].unsqueeze(0).double()
    return torch.stack([d[f"{name}_{s}"] for s in SEEDS]).double()


def window_metrics(d, frame_count):
    methods = ["two", "five", *SPECS]
    assert len(d["teacher"]) == frame_count * 4
    err = {
        name: (predictions(d, name) - predictions(d, "teacher")).square()
        for name in methods
    }
    result = {}
    for label, (start, stop) in SPANS.items():
        for c in (32, 7):
            key = f"{label}_{c}"
            a = {
                k: x[:, :, start:stop, :c]
                .mean((2, 3))
                .reshape(len(x), 4, frame_count)
                .mean(1)
                for k, x in err.items()
            }
            row = {}
            for name, y in a.items():
                x = y.mean(0)
                ref = "pair" if name in ("pair6", "pair_rtc") else "point"
                b = a[ref].mean(0)
                row[name] = {
                    "mse": x.mean().item(),
                    "p95_frame": x.quantile(0.95).item(),
                    "seeds": y.mean(1).tolist(),
                    "quest": x[: frame_count // 2].mean().item(),
                    "pen": x[frame_count // 2 :].mean().item(),
                    "vs": ref,
                    "drop_pct": 100 * (1 - x.mean().item() / b.mean().item()),
                    "wins": int((x < b).sum()),
                    "vs_two_pct": 100 * (1 - x.mean().item() / a["two"].mean().item()),
                    "frame_mse": x.tolist(),
                }
            result[key] = row
    return result


CONTRASTS = {
    "open_close": ("clean_open", "clean_close"),
    "close_shut": ("clean_close", "clean_shut"),
    "put_place": ("clean_put", "clean_place"),
    "put_pick": ("clean_put", "clean_pick"),
    "drawer": ("clean_put", "drawer_put"),
    "background": ("clean_put", "background_put"),
    "gray": ("clean_put", "gray_put"),
    "gray_open_close": ("gray_open", "gray_close"),
    "drawer_open_close": ("drawer_open", "drawer_close"),
    "background_open_close": ("background_open", "background_close"),
    "drawer_interaction": ("clean_open", "clean_close", "drawer_open", "drawer_close"),
    "background_interaction": (
        "clean_open",
        "clean_close",
        "background_open",
        "background_close",
    ),
    "gray_interaction": ("clean_open", "clean_close", "gray_open", "gray_close"),
}
PROBE_MODELS = ["two", "five", "point", "pair", "front6", "pair6", "pair_rtc"]


def change(d, labels, model):
    a, b, *rest = [predictions(d[key], model) for key in labels]
    return a - b if not rest else (a - b) - (rest[0] - rest[1])


def compare(d):
    results = {}
    for name, labels in CONTRASTS.items():
        delta = {m: change(d, labels, m) for m in ["teacher", *PROBE_MODELS]}
        results[name] = {}
        for span, (start, stop) in [
            ("all", (0, 50)),
            ("front6", (0, 6)),
            ("rtc", (10, 32)),
        ]:
            sliced = {
                m: x[:, :, start:stop].reshape(len(x), 4, 16, -1)
                for m, x in delta.items()
            }
            t = sliced["teacher"]
            frame = t.square().mean((0, 1, 3)).sqrt()
            row = {
                "teacher_rms": float(t.square().mean().sqrt()),
                "per_frame_rms": frame.tolist(),
                "quest_rms": float(frame[:8].square().mean().sqrt()),
                "pen_rms": float(frame[8:].square().mean().sqrt()),
            }
            for m in PROBE_MODELS:
                y = sliced[m]
                norm = y.flatten(1).norm(dim=1)
                rel = (y - t).flatten(1).norm(dim=1) / t.norm()
                cosine = (y * t).flatten(1).sum(1) / (norm * t.norm()).clamp_min(1e-16)
                row[m] = {
                    "relative_error": float(rel.mean()),
                    "by_seed": rel.tolist(),
                    "gain": float((norm / t.norm()).mean()),
                    "cosine": float(cosine.mean()),
                }
            results[name][span] = row
    return results


def main():
    late = read("late")
    assert len(late) == 3 + 3 * len(SPECS)
    out = {"late": window_metrics(late, 48)}
    if Path("results2/runtime.json").exists():
        probe = read("probes-full")
        out["middle"] = window_metrics(probe["clean_put"], 16)
        result = compare(probe)
        write("contrast", result)
        write(
            "condition_mse",
            {
                k: {
                    m: float(
                        (predictions(x, m) - predictions(x, "teacher")).square().mean()
                    )
                    for m in PROBE_MODELS
                }
                for k, x in probe.items()
            },
        )
        for k, r in result.items():
            print(
                k,
                *[
                    round(r["all"][n], 6)
                    for n in ["teacher_rms", "quest_rms", "pen_rms"]
                ],
                *[
                    round(r["all"][m]["relative_error"], 3)
                    for m in ["two", "five", "point", "pair", "front6"]
                ],
            )
    write("windows", out)
    for k, r in out.items():
        print(k, "vs matched baseline, %", list(SPANS))
        for m in SPECS:
            print(m, *[round(r[s + "_32"][m]["drop_pct"], 2) for s in SPANS])


if __name__ == "__main__":
    main()
