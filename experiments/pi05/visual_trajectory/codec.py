"""Offline payload experiment. Shared matrices, fixed H=16, no transport headers."""

import json
from pathlib import Path

import numpy as np
import torch
from analyze import check

from trajectory import metrics


class Codec:
    def __init__(self, maps, precision):
        if precision not in ("fp32", "fp16", "mixed"):
            raise ValueError(precision)
        self.enc, self.dec = maps.numpy().astype("<f4").transpose(1, 0, 2, 3)
        self.k = self.enc.shape[1]
        self.dc = "<f2" if precision == "fp16" else "<f4"
        self.rest = "<f4" if precision == "fp32" else "<f2"
        self.bytes = (
            6
            * (np.dtype(self.dc).itemsize + (self.k - 1) * np.dtype(self.rest).itemsize)
            + 16 * 4
        )

    def pack(self, x):
        x = np.asarray(x, dtype="<f4")
        if x.shape != (16, 7) or not np.isfinite(x).all():
            raise ValueError("expected finite 16x7")
        c = (self.enc @ x[:, :6].reshape(16, 2, 3).transpose(1, 0, 2)).transpose(
            1, 0, 2
        )
        dc = c[:1].astype(self.dc)
        high = c[1:].astype(self.rest)
        if not np.isfinite(dc).all() or not np.isfinite(high).all():
            raise OverflowError
        return dc.tobytes() + high.tobytes() + x[:, 6].tobytes()

    def unpack(self, buf):
        if len(buf) != self.bytes:
            raise ValueError("wrong payload length")
        dc = np.frombuffer(buf, self.dc, count=6)
        ac = np.frombuffer(buf, self.rest, count=6 * (self.k - 1), offset=dc.nbytes)
        coeff = (
            np.concatenate([dc, ac])
            .astype("<f4")
            .reshape(self.k, 2, 3)
            .transpose(1, 0, 2)
        )
        result = (self.dec.transpose(0, 2, 1) @ coeff).transpose(1, 0, 2).reshape(16, 6)
        gripper = np.frombuffer(buf, "<f4", count=16, offset=self.bytes - 64)
        x = np.column_stack([result, gripper])
        if not np.isfinite(x).all():
            raise ValueError("nonfinite payload")
        return x


def main():
    p = Path("openloop.npz")
    check(p.read_bytes())
    with np.load(p, allow_pickle=False) as z:
        x = z["predicted"].astype("<f4")
    maps = torch.load("heads/temporal.pt", weights_only=True)
    report = {"reference_fp32_bytes": x[0].nbytes, "variants": {}}
    for k in [2, 4, 8]:
        for name in ["dct", "lie"]:
            for dtype in ["fp32", "mixed", "fp16"]:
                c = Codec(maps[f"k{k}_{name}"], dtype)
                packets = [c.pack(a) for a in x]
                assert all(len(b) == c.bytes for b in packets)
                q = np.stack([c.unpack(b) for b in packets])
                assert q[:, :, 6].tobytes() == x[:, :, 6].tobytes()
                row = metrics(q[:, :, :6].astype(float), x[:, :, :6].astype(float))
                row.update(
                    bytes=c.bytes, ratio=x[0].nbytes / c.bytes, gripper_bit_mismatches=0
                )
                report["variants"][f"k{k}_{name}_{dtype}"] = row
                if k == 4:
                    print(
                        name,
                        dtype,
                        c.bytes,
                        row["pos_mm"]["rmse"],
                        row["pos_mm"]["end_rmse"],
                        row["rot_mrad"]["rmse"],
                    )
    Path("results/codec.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
