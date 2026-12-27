"""New evaluation inputs. No readout training uses any of these frames."""

import hashlib
import json
import time
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from prefix import language, prepare, vision
from prompts import ids

CLIPS = ["quest", "pen", "sim"]
REGIONS = {"real": [(14, 126), (42, 56)], "sim": [(84, 84), (14, 140)]}


def save(name, doc):
    Path(f"outputs/{name}.json").write_text(json.dumps(doc, indent=2, allow_nan=False))


def build():
    rgb, meta = prepare()
    data = {}
    for name in CLIPS[:2]:
        idx = [
            i
            for i, x in enumerate(meta["frames"])
            if x["source"] == name and x["split"] == "test"
        ][1::3]
        assert len(idx) == 8
        data[name] = (rgb[idx], [meta["frames"][i]["frame"] for i in idx])
    cap = cv2.VideoCapture("sim.mp4")
    assert int(cap.get(7)) == 23
    chosen = list(range(1, 23, 3))
    batch = []
    for i in range(23):
        ok, x = cap.read()
        assert ok and x.shape == (288, 512, 3)
        if i in chosen:
            batch.append(
                torch.from_numpy(
                    cv2.cvtColor(x[:256, :256], cv2.COLOR_BGR2RGB)
                ).permute(2, 0, 1)
            )
    cap.release()
    data["sim"] = (
        F.interpolate(
            torch.stack(batch).float() / 255,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        * 2
        - 1,
        chosen,
    )
    return data


@torch.no_grad()
def main():
    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokens = ids()
    assert {len(t) for t in tokens.values()} == {145}
    for p, h in json.loads(Path("prompt-rows.json").read_text()).items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
    info = {
        "regions": REGIONS,
        "sources": {},
        "hash": {
            n: hashlib.sha256(Path(n + ".mp4").read_bytes()).hexdigest() for n in CLIPS
        },
    }
    imgs = []
    strings = []
    positions = []
    demo = []
    for name, (frames, indices) in build().items():
        mapping = {}
        views = [frames]
        for x, y in REGIONS["sim" if name == "sim" else "real"]:
            z = frames.clone()
            z[:, :, y : y + 42, x : x + 42] = 0
            views.append(z)
        demo.extend([v[j] for j in [1, 6] for v in views])
        for view, images in zip(["clean", "roi", "bg"], views, strict=True):
            tasks = (
                list(tokens)
                if view == "clean"
                else (
                    ["pick", "put", "place"]
                    if name == "sim"
                    else ["put", "open", "close"]
                )
            )
            for prompt in tasks:
                mapping[view + "_" + prompt] = list(
                    range(len(strings), len(strings) + 8)
                )
                positions.extend(range(len(imgs), len(imgs) + 8))
                strings.extend([tokens[prompt]] * 8)
            imgs.extend(images)
        info["sources"][name] = {"frames": indices, "idx": mapping}
    import numpy as np

    tile = (
        (
            (
                torch.stack(demo)
                .permute(0, 2, 3, 1)
                .reshape(6, 3, 224, 224, 3)
                .transpose(1, 2)
                .reshape(1344, 672, 3)
                .numpy()
                + 1
            )
            * 127.5
        )
        .round()
        .astype(np.uint8)
    )
    assert cv2.imwrite("outputs/views.jpg", tile[:, :, ::-1])
    features = vision(torch.stack(imgs)).cpu()
    kv = language(features[positions], info, token_rows=strings)
    info.pop("prompt_token_ids")
    assert kv.shape == (18, 2, 288, 1, 401, 256)
    for name, part in zip(CLIPS, kv.split(96, dim=2), strict=True):
        assert all(torch.isfinite(s).all() for s in part.split(1))
        torch.save(part.contiguous(), name + ".pt")
    info.update(
        seconds=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    save("bank", info)
    print("bank", info["seconds"], info["peak_mib"])


if __name__ == "__main__":
    main()
