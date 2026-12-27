"""Inference-only action suffix of lerobot/pi05_base. No VLM or robot controls."""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from fetch_expert import PREFIX, REV, ROOT


def read_weights(root=ROOT):
    idx = json.loads((root / "index.json").read_text())
    if idx["revision"] != REV or len(idx["weights"]) != 208:
        raise ValueError("Unexpected base checkpoint")
    # Copy only the selected contiguous ranges, one tensor at a time.
    parts = idx["parts"]
    expected = json.loads(Path(__file__).with_name("part-sha256.json").read_text())
    if len(parts) != len(expected) or {str(a): sha for a, b, sha in parts} != expected:
        raise ValueError("Unexpected checkpoint parts")
    for a, b, digest in parts:
        p = root / f"{a}.bin"
        if (
            p.stat().st_size != b - a
            or hashlib.sha256(p.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Damaged part {a}")
    out = {}
    for key, spec in idx["weights"].items():
        lo, hi = spec["data_offsets"]
        buf = bytearray()
        for a, b, _ in parts:
            if hi <= a or lo >= b:
                continue
            with (root / f"{a}.bin").open("rb") as f:
                f.seek(max(a, lo) - a)
                buf.extend(f.read(min(b, hi) - max(a, lo)))
        if spec["dtype"] != "F32" or len(buf) != hi - lo:
            raise ValueError(key)
        w = torch.frombuffer(buf, dtype=torch.float32).view(spec["shape"])
        if not torch.isfinite(w).all():
            raise ValueError(key)
        out[key.removeprefix(PREFIX)] = w
    return out


def modulate(x, params):
    scale, shift, gate = params
    u = x.float()
    u = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6)
    return (u * (1 + scale.float()) + shift.float()).to(x.dtype), gate


def rope(x, cs):
    a, b = x.chunk(2, -1)
    return x * cs[0] + torch.cat((-b, a), -1) * cs[1]


class Expert:
    def __init__(self, weights, dtype, device="cuda"):
        self.device, self.dtype = device, dtype
        self.w = {k: w.to(device=device, dtype=dtype) for k, w in weights.items()}
        self.cache = {}
        self.angles = {}
        self.norms = [
            f"layers.{i}.{n}_layernorm.dense"
            for i in range(18)
            for n in ("input", "post_attention")
        ] + ["norm.dense"]

    def proj(self, x, k):
        return F.linear(x, self.w[k + ".weight"], self.w.get(k + ".bias"))

    def modulation(self, i, n):
        f = torch.linspace(0, 1, 512, device=self.device, dtype=torch.float64)
        angle = (1 - i / n) * (2 * math.pi) / (0.004 * 1000**f)
        z = torch.cat((angle.sin(), angle.cos())).reshape(1, 1, 1024).to(self.dtype)
        z = F.silu(self.proj(F.silu(self.proj(z, "time_mlp_in")), "time_mlp_out"))
        return [self.proj(z, k).chunk(3, -1) for k in self.norms]

    def positions(self, p, h):
        key = (p, h)
        if key not in self.angles:
            pos = torch.arange(p, p + h, device=self.device, dtype=torch.float32)
            inv = 10000 ** (
                -torch.arange(128, device=self.device, dtype=torch.float32) / 128
            )
            phase = torch.outer(pos, inv).repeat(1, 2)
            self.angles[key] = (phase.cos().to(self.dtype), phase.sin().to(self.dtype))
        return self.angles[key]

    def velocity(self, x, kv, params, fast):
        batch, h, _ = x.shape
        cs = self.positions(kv.shape[-2], h)
        u = self.proj(x.to(self.dtype), "action_in_proj")
        for i in range(18):
            layer = f"layers.{i}."
            att = layer + "self_attn."
            z, gate = modulate(u, params[2 * i])
            q, k, v = [
                self.proj(z, att + d + "_proj").view(batch, h, -1, 256).transpose(1, 2)
                for d in "qkv"
            ]
            q, k = rope(q, cs), rope(k, cs)
            k = torch.cat((kv[i, 0], k), dim=2)
            v = torch.cat((kv[i, 1], v), dim=2)
            # One shared KV head, 8 query heads. All prefix and action tokens valid.
            if fast:
                y = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
            else:
                scores = (q.float() @ k.float().transpose(-1, -2)) / 16
                y = scores.softmax(-1).to(v.dtype) @ v
            u = u + gate * self.proj(
                y.transpose(1, 2).reshape(batch, h, 2048), att + "o_proj"
            )
            z, gate = modulate(u, params[2 * i + 1])
            mlp = layer + "mlp."
            y = F.gelu(self.proj(z, mlp + "gate_proj"), approximate="tanh") * self.proj(
                z, mlp + "up_proj"
            )
            u = u + gate * self.proj(y, mlp + "down_proj")
        return self.proj(modulate(u, params[-1])[0], "action_out_proj").float()

    @torch.no_grad()
    def sample(self, x, kv, n, cached=True, fast=True):
        if (
            n < 1
            or kv.ndim != 6
            or x.shape[1:] != (50, 32)
            or kv.shape != (18, 2, len(x), 1, kv.shape[-2], 256)
        ):
            raise ValueError("expected x[B,50,32] and KV[18,2,B,1,P,256]")
        if cached and n not in self.cache:
            self.cache[n] = [self.modulation(i, n) for i in range(n)]
        for i in range(n):
            params = self.cache[n][i] if cached else self.modulation(i, n)
            x = x - self.velocity(x, kv, params, fast) / n
        return x


def synthetic(seed, batch, prefix=64, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(batch, 50, 32, device=device, generator=gen)
    kv = torch.randn(18, 2, batch, 1, prefix, 256, device=device, generator=gen)
    return x, kv
