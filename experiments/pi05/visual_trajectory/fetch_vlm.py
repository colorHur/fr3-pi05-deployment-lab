"""Range downloader for the matching pi05_base prefix transformer. No executable weights."""

import hashlib
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fetch_expert import REV, URL, fetch

ROOT = Path.home() / ".cache/fr3-pi05-prefix" / REV[:8]
OFF = 135792
SIZE = 8 * 1024**2
PREFIX = "paligemma_with_expert.paligemma.model."


def read_range(a, b):
    with urllib.request.urlopen(
        urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=34
    ) as r:
        if (
            r.status != 206
            or r.headers.get("Content-Range") != f"bytes {a}-{b - 1}/14467165872"
        ):
            raise ValueError("Content range mismatch")
        data = r.read(b - a)
        if len(data) != b - a:
            raise OSError(f"short read {len(data)}")
        return data


def part(item):
    a, b = item
    dst = ROOT / f"{a}.bin"
    pinned = Path("prefix-sha256.json")
    digest = json.loads(pinned.read_text())[str(a)] if pinned.is_file() else None
    for i in range(7):
        try:
            if (
                dst.exists()
                and dst.stat().st_size == b - a
                and (
                    not digest or hashlib.sha256(dst.read_bytes()).hexdigest() == digest
                )
            ):
                data = dst.read_bytes()
            else:
                data = read_range(a + OFF, b + OFF)
                if digest and hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("Damaged range")
                tmp = dst.with_suffix(".partial")
                tmp.write_bytes(data)
                os.replace(tmp, dst)
            return a, b, hashlib.sha256(data).hexdigest()
        except Exception as ex:
            if i >= 2:
                print(a, i, str(ex)[:100], flush=True)
            if i == 6:
                raise
            time.sleep(min(8, 2**i))


def intervals(head):
    ranges = []
    for a, b in sorted(
        (v["data_offsets"] for k, v in head.items() if k.startswith(PREFIX)),
        reverse=False,
    ):
        if ranges and ranges[-1][1] == a:
            ranges[-1][1] = b
        else:
            ranges.append([a, b])
    return [(lo, min(lo + SIZE, b)) for a, b in ranges for lo in range(a, b, SIZE)]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    header = Path("header.json")
    if not header.exists():
        raw = fetch(0, 262144)
        stop = 8 + int.from_bytes(raw[:8], "little")
        if stop != OFF:
            raise ValueError("Unexpected header length")
        header.write_text(json.dumps(json.loads(raw[8:stop])))
    if (
        hashlib.sha256(header.read_bytes()).hexdigest()
        != "1822c05823be8bcc45459a504cccb45a7ff61937a55841fb935c22652e2849cf"
    ):
        raise ValueError("Checkpoint header digest mismatch")
    head = json.loads(header.read_text())
    items = intervals(head)
    # Fetch vision first, then language layers.
    items.sort(key=lambda t: (t[0] < 12799418496, t[0]))
    print(len(items), sum(b - a for a, b in items))
    t = time.monotonic()
    records = []
    fails = []
    with ThreadPoolExecutor(12) as pool:
        jobs = {pool.submit(part, item): item for item in items}
        for future in as_completed(jobs):
            try:
                records.append(future.result())
            except (OSError, ValueError, RuntimeError):
                fails.append(jobs[future])
            n = len(records)
            if n % 20 == 0 or n in (1, 5, 10, len(items)):
                print(
                    n,
                    len(items),
                    round(time.monotonic() - t, 2),
                    len(fails),
                    flush=True,
                )
                (ROOT / "parts.json").write_text(json.dumps(sorted(records)))
    if fails:
        raise RuntimeError(fails)
    (ROOT / "header.json").write_text(json.dumps(head))
    print("complete", len(records))


if __name__ == "__main__":
    main()
