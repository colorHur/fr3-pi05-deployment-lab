"""Select equal-token English instructions and fetch only the extra frozen embedding rows."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch_inputs import phrase
from fetch_vlm import OFF, read_range

sys.path.insert(0, "deps")
import sentencepiece as sp

TASKS = {
    "put": "put the object in the drawer",
    "place": "place the object in the drawer",
    "open": "open the drawer on the left",
    "close": "close the drawer on the left",
    "shut": "shut the drawer on the left",
    "pick": "pick up the small red object",
}


def ids():
    spm = sp.SentencePieceProcessor(model_file="tokenizer.model")
    encoded = {
        k: spm.encode(
            f"Task: {t}, State: " + " ".join(["128"] * 32) + ";\nAction: ", add_bos=True
        )
        for k, t in TASKS.items()
    }
    assert encoded["put"] == phrase()
    return encoded


def fetch_row(i):
    import time

    f = Path(f"tokrows/{i}.bin")
    if not f.exists():
        start = OFF + 2765291648 + i * 8192
        for attempt in range(5):
            try:
                data = read_range(start, start + 8192)
                f.write_bytes(data)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    blob = f.read_bytes()
    if len(blob) != 8192:
        raise ValueError(f)
    return str(f), hashlib.sha256(blob).hexdigest()


if __name__ == "__main__":
    tokens = ids()
    assert {len(v) for v in tokens.values()} == {145}
    with ThreadPoolExecutor(4) as pool:
        hashes = dict(
            pool.map(fetch_row, sorted({i for v in tokens.values() for i in v}))
        )
    path = Path("prompt-rows.json")
    if path.exists() and json.loads(path.read_text()) != hashes:
        raise ValueError("Frozen row mismatch")
    path.write_text(json.dumps(hashes, indent=2))
    print(len(hashes), "rows")
