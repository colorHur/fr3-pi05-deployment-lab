"""Open-loop diagnostics for an externally provided, pinned validation archive.

No weights are fitted. Only measurements and counts are exported.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct
from scipy.spatial.transform import Rotation

REV = "6be4c96694d914137ef83b00c627e2452aef055b"
URL = f"https://raw.githubusercontent.com/wtzizi/pi05-franka-deployment/{REV}/evaluation/data/openloop.npz"
SHA = "36fe1a328ac3f19d5e2de7331f34bef609874b531c312ab21d013efa88c59897"


def check(data):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected archive digest")


def rotations(v):
    r = Rotation.identity(len(v))
    result = []
    for t in range(v.shape[1]):
        r = Rotation.from_rotvec(v[:, t]) * r
        result.append(r.as_rotvec())
    return np.stack(result, axis=1)


def angle(a, b):
    x = Rotation.from_rotvec(a.reshape(-1, 3))
    y = Rotation.from_rotvec(b.reshape(-1, 3))
    return (x * y.inv()).magnitude().reshape(a.shape[:2])


def horizon(errors):
    dist = np.linalg.norm(errors, axis=-1)
    rows = []
    for i in range(dist.shape[1]):
        e = dist[:, i]
        rows.append(
            {
                "step": i + 1,
                "mean_mm": float(e.mean()),
                "p95_mm": float(np.percentile(e, 95)),
                "above_10mm": int((e > 10).sum()),
                "ever_above_10mm": int((dist[:, : i + 1].max(1) > 10).sum()),
            }
        )
    return rows


def decomposition(dx):
    # Endpoint squared error is the sum of squared increments plus all cross terms.
    diag = np.square(dx).sum((1, 2)).mean()
    endpoint = np.square(dx.sum(1)).sum(1).mean()
    cross = 2 * sum(
        (dx[:, i] * dx[:, j]).sum(1).mean()
        for i in range(dx.shape[1])
        for j in range(i)
    )
    np.testing.assert_allclose(diag + cross, endpoint, rtol=1e-10, atol=1e-10)
    mean = dx.mean(0)
    bias = np.square(mean.sum(0)).sum() - np.square(mean).sum()
    return {
        "diagonal_mm2": float(diag),
        "cross_mm2": float(cross),
        "endpoint_mm2": float(endpoint),
        "cross_fraction": float(cross / endpoint) if endpoint else None,
        "fixed_mean_cross_mm2": float(bias),
        "centered_cross_mm2": float(cross - bias),
    }


def events(actual, predicted):
    delays = []
    counts = {
        k: 0
        for k in (
            "hold",
            "switch",
            "miss",
            "wrong_start_or_complex",
            "false_switch_windows",
            "false_edges",
            "wrong_constant",
            "early",
            "exact",
            "late",
        )
    }
    for a, b in zip(actual, predicted, strict=True):
        truth = np.flatnonzero(a[1:] != a[:-1]) + 1
        edges = np.flatnonzero(b[1:] != b[:-1]) + 1
        if not len(truth):
            counts["hold"] += 1
            counts["false_switch_windows"] += int(len(edges) > 0)
            counts["false_edges"] += len(edges)
            counts["wrong_constant"] += int(not len(edges) and b[0] != a[0])
        else:
            counts["switch"] += 1
            if len(truth) != 1 or a[0] != b[0] or len(edges) > 1:
                counts["wrong_start_or_complex"] += 1
            elif not len(edges):
                counts["miss"] += 1
            else:
                lag = int(edges[0] - truth[0])
                delays.append(lag)
                counts["early" if lag < 0 else "late" if lag > 0 else "exact"] += 1
    return dict(
        **counts,
        delays_steps=sorted(delays),
        wrong_steps=int(np.count_nonzero(actual != predicted)),
        switch_wrong_steps=int(
            (actual != predicted)[(actual[:, 1:] != actual[:, :-1]).any(1)].sum()
        ),
    )


def compress(actions, k):
    """DCT across time only. Preserve DC exactly, leave the binary gripper alone."""
    if not 1 <= k <= actions.shape[1]:
        raise ValueError("bad coefficient count")
    z = dct(actions, axis=1, norm="ortho")
    z[:, k:] = 0
    return idct(z, axis=1, norm="ortho")


def evaluate(path):
    check(path.read_bytes())
    with np.load(path, allow_pickle=False) as d:
        a, b, xyz, rv, task = (
            d[k] for k in ("predicted", "expected", "position", "rotation", "task")
        )
    if (
        a.shape != b.shape
        or a.shape != (186, 16, 7)
        or not np.isin(b[:, :, 6], [0, 1]).all()
    ):
        raise ValueError("expected 186 windows, binary feedback labels")
    if not all(np.isfinite(v).all() for v in (a, b, xyz, rv)):
        raise ValueError("nonfinite input")
    np.testing.assert_allclose(
        np.cumsum(b[:, :, :3].astype(float), 1), xyz, atol=3e-6, rtol=0
    )
    np.testing.assert_allclose(angle(rotations(b[:, :, 3:6]), rv), 0, atol=3e-5)
    pos = np.cumsum(a[:, :, :3], 1)
    rot = rotations(a[:, :, 3:6])
    e = (pos - xyz) * 1000
    ang = angle(rot, rv)
    target = b[:, :, 6] >= 0.5
    pred = a[:, :, 6] >= 0.5
    report = {
        "source_commit": REV,
        "source_sha256": SHA,
        "groups": {},
        "gripper": events(target, pred),
        "dct": {},
    }
    for key, m in [
        ("all", np.ones(len(a), bool)),
        ("pen", task == "pen"),
        ("tape", task == "tape"),
    ]:
        dist = np.linalg.norm(e[m], axis=-1)
        report["groups"][key] = {
            "n": int(m.sum()),
            "rmse_mm": float(np.sqrt((dist**2).mean(1)).mean()),
            "mean_angle_rad": float(ang[m].mean()),
            "gripper_accuracy": float((target[m] == pred[m]).mean()),
            "horizon": horizon(e[m]),
            "decomposition": decomposition((a[m, :, :3] - b[m, :, :3]) * 1000),
        }
    for k in (1, 2, 4, 8, 16):
        v = compress(a[:, :, :6], k)
        pos2 = v[:, :, :3].cumsum(1)
        rot2 = rotations(v[:, :, 3:])
        pathdiff = np.linalg.norm(pos2 - pos, axis=-1) * 1000
        np.testing.assert_allclose(pos2[:, -1], pos[:, -1], atol=1e-12, rtol=0)
        d2 = 1000 * np.linalg.norm(pos2 - xyz, axis=-1)
        report["dct"][k] = {
            "scalars": k * 6,
            "path_peak_p95_mm": float(np.percentile(pathdiff.max(1), 95)),
            "max_position_drift_mm": float(pathdiff[:, -1].max()),
            "rotation_final_max_rad": float(angle(rot2, rot)[:, -1].max()),
            "rmse_vs_reference_mm": float(np.sqrt((d2**2).mean(1)).mean()),
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument(
        "--fetch", action="store_true", help="download pinned public data if missing"
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.fetch and not args.archive.exists():
        with urllib.request.urlopen(URL, timeout=30) as f:
            payload = f.read(400000)
        check(payload)
        with args.archive.open("xb") as f:
            f.write(payload)
    r = evaluate(args.archive)
    if args.output:
        args.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    g = r["groups"]["all"]
    print("RMSE (mm)", g["rmse_mm"], "angle (rad)", g["mean_angle_rad"])
    print("step | mean mm | P95 mm | above 10 mm")
    for row in g["horizon"]:
        print(
            row["step"],
            round(row["mean_mm"], 3),
            round(row["p95_mm"], 3),
            row["above_10mm"],
        )
    print("events", r["gripper"])
    print("decomposition", g["decomposition"])
    for k, v in r["dct"].items():
        print(k, v)
