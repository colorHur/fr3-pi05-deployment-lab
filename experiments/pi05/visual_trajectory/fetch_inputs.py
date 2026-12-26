"""Only the public inputs needed for these two experiments, pinned by SHA-256."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from analyze import SHA, URL

from fetch_vlm import OFF, read_range
from trajectory import SIM_SHA


def phrase():
    import sentencepiece as sp

    prompt = (
        "Task: put the object in the drawer, State: "
        + " ".join(["128"] * 32)
        + ";\nAction: "
    )
    return sp.SentencePieceProcessor(model_file="tokenizer.model").encode(
        prompt, add_bos=True
    )


def ensure(path, digest, fetch):
    p = Path(path)
    if p.exists():
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise OSError(f"Local file differs: {path}")
        return
    for i in range(5):
        try:
            data = fetch()
            if hashlib.sha256(data).hexdigest() != digest:
                raise OSError(path)
            p.write_bytes(data)
            return
        except Exception:
            if i == 4:
                raise
            time.sleep(2**i)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["visual", "trajectory"])
    mode = parser.parse_args().mode
    tokens = json.loads(Path("token-sha256.json").read_text())
    sources = {
        "tokenizer.model": (
            "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
            tokens["tokenizer.model"],
        ),
        "openloop.npz": (URL, SHA),
        "quest.mp4": (
            "https://raw.githubusercontent.com/colorHur/fr3-pi05-deployment-lab/9b6141c931b5e930551148505f043041232e334b/media/quest-teleop.mp4",
            "f7ff78d231611f5e8f24673cafa7337efe6070c8f0636daca531f0ce77e0b1da",
        ),
        "pen.mp4": (
            "https://raw.githubusercontent.com/wtzizi/pi05-franka-deployment/6be4c96694d914137ef83b00c627e2452aef055b/docs/media/drawer-pen.mp4",
            "ebac047eeac507399741cf8718ef48bb921a8d3028b344a87297e3c78c8c32c4",
        ),
        "lift.hdf5": (
            "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/74fa018461f479cd9fd15b924a16103012096203/v1.5/lift/ph/low_dim_v15.hdf5",
            SIM_SHA,
        ),
    }
    for file, (url, digest) in sources.items():
        if (file in ("openloop.npz", "lift.hdf5")) != (mode == "trajectory"):
            continue

        def get(u=url):
            with urllib.request.urlopen(u, timeout=90) as f:
                return f.read(30000000)

        ensure(file, digest, get)
    if mode == "trajectory":
        print("Verified simulation demonstrations and real windows")
        return
    Path("tokrows").mkdir(exist_ok=True)
    for i in sorted(set(phrase())):
        start = OFF + 2765291648 + i * 8192
        name = f"tokrows/{i}.bin"
        ensure(name, tokens[name], lambda a=start: read_range(a, a + 8192))
    print("Verified inputs and prompt rows")


if __name__ == "__main__":
    main()
