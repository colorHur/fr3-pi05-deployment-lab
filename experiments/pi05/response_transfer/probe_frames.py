"""Fresh temporal block from the previously unused 40% to 60% of each clip."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from prefix import MEDIA


def collect():
    frames = []
    meta = []
    old = json.loads(Path("results/frames.json").read_text())["frames"]
    for name in MEDIA:
        cap = cv2.VideoCapture(name + ".mp4")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        chosen = [int(n * t) for t in np.linspace(0.40, 0.60, 8)]
        assert not set(chosen) & {r["frame"] for r in old if r["source"] == name}
        for i in range(chosen[-1] + 1):
            assert cap.grab()
            if i not in chosen:
                continue
            ok, frame = cap.retrieve()
            assert ok
            if name == "quest":
                frame = frame[:540]
            h, w = frame.shape[:2]
            hh = int(224 * h / w)
            x = (
                torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                .permute(2, 0, 1)
                .float()
                / 255
            )
            top = (224 - hh) // 2
            x = F.interpolate(
                x[None], size=(hh, 224), mode="bilinear", align_corners=False
            )[0]
            frame = F.pad(x, (0, 0, top, 224 - hh - top)) * 2 - 1
            frames.append(frame)
            meta.append(
                {
                    "source": name,
                    "frame": i,
                    "seconds": i / fps,
                    "top": top,
                    "height": hh,
                }
            )
        cap.release()
    return torch.stack(frames), meta


def sheet(x):
    return (
        (
            (
                x.permute(0, 2, 3, 1)
                .reshape(-1, 4, 224, 224, 3)
                .transpose(1, 2)
                .reshape(-1, 896, 3)
                .numpy()
                + 1
            )
            * 127.5
        )
        .round()
        .astype(np.uint8)[:, :, ::-1]
    )


if __name__ == "__main__":
    x, meta = collect()
    cv2.imwrite("frames-view.jpg", sheet(x))
