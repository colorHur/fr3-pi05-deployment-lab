"""Factorial instruction/image interventions at constant token count and state."""

import hashlib
import json
import time
from pathlib import Path

import cv2
import torch

from prefix import language, vision
from probe_frames import collect, sheet
from prompts import TASKS, ids

REGIONS = {"drawer": (14, 126), "background": (42, 56)}


def views(frames):
    bank = {"clean": frames}
    for key, (x, y) in REGIONS.items():
        masked = frames.clone()
        masked[:, :, y : y + 42, x : x + 42] = 0
        bank[key] = masked
    # Preserve the black letterbox in all conditions.
    gray = frames.clone()
    for i, (top, height) in enumerate([(49, 126)] * 8 + [(34, 156)] * 8):
        gray[i, :, top : top + height, :] = 0
    bank["gray"] = gray
    return bank


@torch.no_grad()
def main():
    t = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for p, h in json.loads(Path("prompt-rows.json").read_text()).items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
    x, meta = collect()
    assert [(v["top"], v["height"]) for v in meta] == [(49, 126)] * 8 + [(34, 156)] * 8
    bank = views(x)
    demo = torch.cat(
        [torch.stack([v[i] for v in bank.values()]) for i in [2, 6, 9, 14]]
    )
    cv2.imwrite("results2/masks.png", sheet(demo))
    enc = vision(torch.cat(list(bank.values()))).cpu().chunk(4)
    tokens = ids()
    conditions = {}
    encoded = []
    strings = []
    for view, im in zip(bank, enc, strict=True):
        for instruction in TASKS if view == "clean" else ["put", "open", "close"]:
            n = 16 if view != "gray" else 2
            indices = list(range(16)) if n == 16 else [0, 8]
            begin = len(strings)
            encoded.append(im[indices])
            strings.extend([tokens[instruction]] * n)
            conditions[view + "_" + instruction] = [
                begin + (i if n == 16 else i // 8) for i in range(16)
            ]
    # Repeat two real inputs to detect numerical variation with batch layout.
    encoded.append(enc[0][[0, 1]])
    strings.extend([tokens["put"]] * 2)
    report = {
        "frames": meta,
        "tasks": TASKS,
        "tokens": tokens,
        "mask_regions": REGIONS,
        "condition_index": conditions,
    }
    kv = language(torch.cat(encoded), report, token_rows=strings)
    report.pop("prompt_token_ids")
    assert torch.isfinite(kv).all()
    rel = float(
        (kv[:, :, :2].float() - kv[:, :, -2:].float()).norm()
        / kv[:, :, :2].float().norm()
    )
    assert rel < 0.002
    report.update(
        duplicate_rel=rel,
        elapsed_s=time.monotonic() - t,
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
    )
    torch.save(kv, "probe.pt")
    Path("results2/conditions.json").write_text(json.dumps(report, indent=2))
    print(kv.shape, rel, report["elapsed_s"])


if __name__ == "__main__":
    main()
