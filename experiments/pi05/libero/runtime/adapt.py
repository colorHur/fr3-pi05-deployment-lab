"""Unmerged BF16 low rank branches with FP32 master matrices. Shared at training and test."""

from goal import *
import policy as M
import math, torch as t
from torch.nn import functional as F
from expert import Expert, rope
import os

rank = 8
alpha = 16


def newpair(d, o):
    a = t.empty(rank, d, device="cuda").uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d))
    b = t.zeros(o, rank, device="cuda")
    return a.requires_grad_(), b.requires_grad_()


def delta(x, ab):
    a, b = ab
    return F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype)) * (alpha / rank)


class Adapt(Expert):
    def setup(self, kind, seed):
        t.manual_seed(seed)
        self.ad = {}
        self.av = {}
        if kind == "base":
            return
        assert kind in ("expert", "joint")
        for i in range(18):
            for target in ("q", "v"):
                key = f"layers.{i}.self_attn.{target}_proj"
                o, d = self.w[key + ".weight"].shape
                self.ad[key] = newpair(d, o)
        if kind == "joint":
            self.av = {k: newpair(2048, 256) for k in ["k", "v"]}

    def params(self):
        return [p for v in [self.ad, self.av] for ab in v.values() for p in ab]

    def proj(self, x, k):
        y = super().proj(x, k)
        if k in self.ad:
            y = y + delta(x, self.ad[k])
        return y

    def apply_vlm(self, kv, z):
        if not self.av:
            return kv
        dk = rope(delta(z, self.av["k"]).unsqueeze(1), self.positions(0, z.size(1)))
        dv = delta(z, self.av["v"]).unsqueeze(1)
        return t.cat((kv[:-1], (kv[-1] + t.stack([dk, dv])).unsqueeze(0)), 0)

    def cond(self, ts):
        f = t.linspace(0, 1, 512, device=self.device, dtype=t.float64)
        angle = ts[:, None, None] * (2 * math.pi) / (0.004 * 1000**f)
        z = t.cat((angle.sin(), angle.cos()), -1).to(self.dtype)
        z = F.silu(self.proj(F.silu(self.proj(z, "time_mlp_in")), "time_mlp_out"))
        return [self.proj(z, k).chunk(3, -1) for k in self.norms]

    def draw(self, x, kv, n=10):
        if n not in self.cache:
            self.cache[n] = [self.modulation(i, n) for i in range(n)]
        for p in self.cache[n]:
            x = x - self.velocity(x, kv, p, True) / n
        return x

    def select(self, arm):
        self.ad = {}
        self.av = {}
        if arm == "base":
            return
        snap = t.load("runs/" + arm + ".pt", map_location="cuda", weights_only=True)
        self.ad = snap["ad"]
        self.av = snap["av"]
        assert len(self.ad) == 36 and len(self.av) == (
            2 if arm.startswith("joint") else 0
        )


def getmodel():
    t.set_num_threads(2)
    return Adapt(
        {
            k.removeprefix(M.e): M.read(k).cuda()
            for k in M.h
            if k.startswith((M.e, "action_", "time_mlp"))
        },
        M.dt,
    )


def prompt_to(k, text=None):
    tok = M.sp.SentencePieceProcessor(model_file=os.environ["PI05_TOKENIZER"])
    ids = tok.encode(text or prompt(k), add_bos=True) + tok.encode("\n")
    M.emb = t.stack(
        [M.read("paligemma_with_expert.paligemma.lm_head.weight", j) for j in ids]
    )[None].cuda() * math.sqrt(2048)


def for_eval():
    M.load(prompt("plate"))
    m = Adapt(M.expert.w, M.dt)
    M.expert = m
    m.select("base")
    return m
