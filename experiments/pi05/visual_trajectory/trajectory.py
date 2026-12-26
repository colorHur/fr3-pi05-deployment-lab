"""Learn a temporal bottleneck on robomimic train only. Evaluate frozen maps on external windows."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from analyze import SHA, angle, check, rotations
from scipy.fft import dct
from scipy.spatial.transform import Rotation

SIM_SHA = "2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540"
N = 16


def sim_data(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SIM_SHA:
        raise ValueError("Unexpected lift dataset")
    out = {}
    with h5py.File(path, "r") as f:
        assert not set(f["mask/train"][:]) & set(f["mask/valid"][:])
        for split in ("train", "valid"):
            windows = []
            for key in f["mask/" + split][:]:
                ep = f["data"][key.decode()]
                a, b = ep["obs"], ep["next_obs"]
                rot = lambda obs: Rotation.from_quat(obs["robot0_eef_quat"][:])
                dp = b["robot0_eef_pos"][:] - a["robot0_eef_pos"][:]
                dr = (rot(b) * rot(a).inv()).as_rotvec()
                # Disjoint windows, no episode boundaries. No gripper channel fitted.
                x = np.column_stack([dp, dr])
                windows.append(x[: len(x) // N * N].reshape(-1, N, 6))
            out[split] = torch.tensor(np.concatenate(windows), dtype=torch.float64)
            out[split + "_episodes"] = len(windows)
    return out


def mul(a, b):
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    return torch.cat(
        (
            av * bw + bv * aw + torch.linalg.cross(av, bv),
            aw * bw - (av * bv).sum(-1, keepdim=True),
        ),
        -1,
    )


def integrate(x):
    half = x.norm(dim=-1, keepdim=True) / 2
    q = torch.cat((x * 0.5 * torch.sinc(half / torch.pi), half.cos()), -1)
    # Prefix product, later increments left multiply earlier ones.
    stride = 1
    while stride < x.size(1):
        q = torch.cat([q[:, :stride], mul(q[:, stride:], q[:, :-stride])], 1)
        stride *= 2
    return q


def geodesic(a, b):
    d = mul(a, torch.cat([-b[..., :3], b[..., 3:]], -1))
    return 2 * torch.atan2(d[..., :3].norm(dim=-1), d[..., 3].abs())


def basis(k):
    return torch.tensor(dct(np.eye(N), axis=0, norm="ortho")[:k])


def fixed_encoder(k, weight):
    # Minimal increment + path error in the fixed DCT span, subject to exact DC.
    b = basis(k)
    c = torch.ones(N, N, dtype=b.dtype).tril()
    metric = torch.eye(N, dtype=b.dtype) + weight * c.T @ c
    a = b[1:]
    return torch.cat(
        [
            b[:1],
            torch.linalg.solve(
                a @ metric @ a.T, a @ metric @ (torch.eye(N) - b[:1].T @ b[:1])
            ),
        ]
    )


def train(x, k, loss):
    # Learn encoder AND decoder for a k-dimensional temporal code per channel.
    # DC is fixed, all other rows are mean-free. Share parameters over x,y,z.
    b = basis(k)
    e = torch.nn.Parameter(b[1:].clone())
    d = torch.nn.Parameter(b[1:].clone())
    opt = torch.optim.LBFGS(
        [e, d],
        lr=0.8,
        max_iter=50,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-11,
    )
    scale = x.square().sum(-1).mean().clamp_min(1e-12)
    if loss == "lie":
        target = integrate(x)

    def matrices():
        dc = b[:1]
        return tuple(torch.cat([dc, m - m.mean(1, keepdim=True)]) for m in [e, d])

    def closure():
        opt.zero_grad()
        enc, dec = matrices()
        y = dec.T @ (enc @ x)
        err = y - x
        z = err.square().sum(-1)
        if loss == "path":
            z = z + err.cumsum(1).square().sum(-1)
        elif loss == "lie":
            z = z + geodesic(integrate(y), target).square()
        val = z.mean() / scale
        val.backward()
        return val

    opt.step(closure)
    return torch.stack(matrices()).detach()


def apply(weights, x):
    parts = []
    for a, (enc, dec) in zip(x.split(3, -1), weights, strict=True):
        parts.append(dec.T @ (enc @ a))
    return torch.cat(parts, -1)


def metrics(q, teacher, gt=None):
    d = q - teacher
    xyz = np.linalg.norm(d[:, :, :3].cumsum(1), axis=-1) * 1000
    r = rotations(q[:, :, 3:6])
    rot = angle(r, rotations(teacher[:, :, 3:6])) * 1000
    rms = lambda v: float(np.sqrt(np.mean(v**2)))

    def stats(v):
        return {
            "rmse": rms(v),
            "p95": float(np.percentile(v, 95)),
            "worst": float(v.max()),
            "end_rmse": rms(v[:, -1]),
        }

    result = {
        "pos_mm": stats(xyz),
        "rot_mrad": stats(rot),
        "step_mm": rms(np.linalg.norm(d[:, :, :3], axis=-1) * 1000),
        "step_mrad": rms(np.linalg.norm(d[:, :, 3:], axis=-1) * 1000),
    }
    if gt is not None:
        pos, rv = gt
        result["gt_pos_mm"] = stats(
            1000 * np.linalg.norm(q[:, :, :3].cumsum(1) - pos, axis=-1)
        )
        result["gt_rot_mrad"] = stats(1000 * angle(r, rv))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sim", type=Path)
    p.add_argument("real", type=Path)
    args = p.parse_args()
    s = sim_data(args.sim)
    maps = {}
    for k in [2, 4, 8]:
        b = basis(k)
        base = torch.stack([b, b])
        exact = torch.stack([fixed_encoder(k, 1.0), b])

        def fit(mode, k=k):
            return torch.stack(
                [
                    train(t, k, mode if i else min_mode(mode))
                    for i, t in enumerate(s["train"].split(3, -1))
                ]
            )

        def min_mode(mode):
            return "path" if mode == "lie" else mode

        for name, w in [
            ("dct", torch.stack([base, base])),
            ("fixed_path", torch.stack([exact, exact])),
            ("point", fit("point")),
            ("path", fit("path")),
            ("lie", fit("lie")),
        ]:
            maps[f"k{k}_{name}"] = w
            print("trained", k, name, flush=True)
    torch.save(maps, "heads/temporal.pt")
    # Only after freezing the complete grid do we open the real validation set.
    check(args.real.read_bytes())
    with np.load(args.real, allow_pickle=False) as z:
        x = torch.tensor(z["predicted"][:, :, :6])
        pos, rv, task = z["position"], z["rotation"], z["task"]
        y = z["expected"]
        np.testing.assert_allclose(y[:, :, :3].astype(float).cumsum(1), pos, atol=3e-6)
        np.testing.assert_allclose(angle(rotations(y[:, :, 3:6]), rv), 0, atol=3e-5)
    report = {
        "train_sha": SIM_SHA,
        "test_sha": SHA,
        "sim": {k: (len(v) if torch.is_tensor(v) else v) for k, v in s.items()},
        "groups": {},
    }
    for key, mask in [
        ("all", np.ones(len(task), bool)),
        ("pen", task == "pen"),
        ("tape", task == "tape"),
        ("sim_valid", None),
    ]:
        a = s["valid"] if mask is None else x[mask]
        gt = None if mask is None else (pos[mask], rv[mask])
        rows = {"n": len(a), "original": metrics(a.numpy(), a.numpy(), gt)}
        for label, w in maps.items():
            q = apply(w, a)
            torch.testing.assert_close(q.sum(1), a.sum(1), rtol=0, atol=1e-12)
            rows[label] = metrics(q.numpy(), a.numpy(), gt)
            if key == "all":
                print(
                    label,
                    *[
                        round(rows[label][k]["rmse"], 7)
                        for k in ("pos_mm", "rot_mrad", "gt_pos_mm", "gt_rot_mrad")
                    ],
                )
        report["groups"][key] = rows
    Path("results/trajectory.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
