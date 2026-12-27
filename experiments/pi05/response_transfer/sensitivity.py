"""Leave-one-frame-out sensitivity of paired relative-error reductions. No refit."""

import torch

from distill import SEEDS, SOURCES, jsonwrite, read
from evaluate import TARGETS
from metrics import contrast, patterns


def jackknife(data, t, src, key):
    pairs = patterns(t == "sim")[key]

    def diff(model):
        return contrast({c: data[c][model].double() for c in pairs}, pairs)

    y = diff("teacher")
    per_frame = {}
    for tag in ("point", "joint", "strong"):
        d = torch.stack(
            [(diff(f"{src}/{tag}/{s}") - y).square().sum((0, 2, 3)) for s in SEEDS]
        )
        full = d.sum(1, keepdim=True)
        per_frame[tag] = (full - d).sqrt().mean(0)
    result = {}
    for tag in ["joint", "strong"]:
        delta = 100 * (1 - per_frame[tag] / per_frame["point"])
        result[tag] = {
            "leave_one_frame_out_pct": delta.tolist(),
            "low": float(delta.min()),
            "high": float(delta.max()),
        }
    return result


def main():
    doc = {}
    for t in TARGETS:
        data = read(f"outputs/{t}-pred.pt")
        doc[t] = {
            src: {
                key: jackknife(data, t, src, key)
                for key in [
                    "language",
                    "vision",
                    "interaction",
                    "background",
                    "place",
                    "shut",
                ]
            }
            for src in SOURCES
        }
    jsonwrite("outputs/sensitivity.json", doc)


if __name__ == "__main__":
    main()
