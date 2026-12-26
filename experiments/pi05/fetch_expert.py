"""Download only base action-expert tensors. No credentials, remote code or pickle."""

import concurrent.futures as cf
import hashlib
import json
import os
import struct
import time
import urllib.request
from pathlib import Path

REV = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
URL = f"https://huggingface.co/lerobot/pi05_base/resolve/{REV}/model.safetensors"
ROOT = Path.home() / ".cache/fr3-pi05-expert" / REV[:8]
PREFIX = "paligemma_with_expert.gemma_expert.model."


def fetch(a, b):
    for trial in range(4):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=60) as s:
                if (
                    s.status != 206
                    or s.headers.get("Content-Range")
                    != f"bytes {a}-{b - 1}/14467165872"
                ):
                    raise ValueError(
                        "unexpected range " + str(s.headers.get("Content-Range"))
                    )
                data = s.read(b - a)
                if len(data) != b - a:
                    raise EOFError("short read")
                return data
        except Exception as exc:
            print(a, b, type(exc).__name__, str(exc)[:90], flush=True)
            if trial == 3:
                raise
            time.sleep(2**trial)


def main():
    expected = json.loads(Path(__file__).with_name("part-sha256.json").read_text())
    ROOT.mkdir(exist_ok=True, parents=True)
    raw = fetch(0, 262144)
    size = 8 + struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:size])
    chosen = {
        k: v
        for k, v in head.items()
        if k.startswith(
            (
                PREFIX,
                "action_in_proj.",
                "action_out_proj.",
                "time_mlp_in.",
                "time_mlp_out.",
            )
        )
    }
    if len(chosen) != 208 or any(x["dtype"] != "F32" for x in chosen.values()):
        raise ValueError("Unexpected tensor layout")
    ranges = []
    for a, b in sorted(x["data_offsets"] for x in chosen.values()):
        if ranges and a == ranges[-1][1]:
            ranges[-1][1] = b
        else:
            ranges.append([a, b])
    part = 8 * 1024 * 1024
    chunks = [(a, min(a + part, hi)) for lo, hi in ranges for a in range(lo, hi, part)]

    def save(ab):
        a, b = ab
        dst = ROOT / f"{a}.bin"
        digest = expected[str(a)]
        if (
            not dst.exists()
            or dst.stat().st_size != b - a
            or hashlib.sha256(dst.read_bytes()).hexdigest() != digest
        ):
            data = fetch(a + size, b + size)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected checksum for {a}")
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
        return (a, b, hashlib.sha256(dst.read_bytes()).hexdigest())

    t = time.monotonic()
    print("ranges", ranges, "chunks", len(chunks), flush=True)
    with cf.ThreadPoolExecutor(4) as pool:
        records = []
        for i, rec in enumerate(pool.map(save, chunks)):
            records.append(rec)
            if i % 10 == 0:
                print(
                    i + 1,
                    "of",
                    len(chunks),
                    round(time.monotonic() - t, 1),
                    "s",
                    flush=True,
                )
    (ROOT / "index.json").write_text(
        json.dumps({"revision": REV, "weights": chosen, "parts": records}, indent=2)
    )
    print("complete", len(records), flush=True)


if __name__ == "__main__":
    main()
