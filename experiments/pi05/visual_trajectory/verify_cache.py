"""Offline integrity audit, before inference. Hash input files and pinned range cache."""

import hashlib
import json
from pathlib import Path

from fetch_vlm import ROOT, intervals


def audit():
    head = Path("header.json")
    if (
        hashlib.sha256(head.read_bytes()).hexdigest()
        != "1822c05823be8bcc45459a504cccb45a7ff61937a55841fb935c22652e2849cf"
    ):
        raise ValueError(head)
    path = Path("prefix-sha256.json")
    hashes = json.loads(path.read_text())
    parts = intervals(json.loads(head.read_text()))
    assert len(parts) == 1143 == len(hashes)
    for a, b in parts:
        filename = ROOT / f"{a}.bin"
        if (
            filename.stat().st_size != b - a
            or hashlib.sha256(filename.read_bytes()).hexdigest() != hashes[str(a)]
        ):
            raise OSError(filename)
    token_files = json.loads(Path("token-sha256.json").read_text())
    for f, digest in token_files.items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest() != digest:
            raise OSError(f)
    print("OK", len(hashes), "prefix ranges", len(token_files), "tokenizer files")


if __name__ == "__main__":
    audit()
