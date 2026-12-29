"""Low-memory PyTorch inference for the local LeRobot pi05_libero_base conversion.
OpenPI LIBERO settings: horizon 10, no encoded state, two valid RGB images.
"""

import sys, os, json, math, time, hashlib
from pathlib import Path
import torch, numpy as np
import torch.nn.functional as F
from PIL import Image
import sentencepiece as sp
from expert import Expert, rope

D = Path(os.environ["PI05_WEIGHTS"])
with (D / "0" if D.is_dir() else D).open("rb") as fp:
    size = int.from_bytes(fp.read(8), "little")
    if not (8 < size < 16 * 1024 * 1024):
        raise ValueError("Bad safetensors header")
    h = json.loads(fp.read(size))
start = size + 8
p = "paligemma_with_expert.paligemma.model."
e = "paligemma_with_expert.gemma_expert.model."
dt = torch.bfloat16


def read(k, row=None):
    s = h[k]
    assert s["dtype"] == "F32"
    a, b = s["data_offsets"]
    a += start
    b += start
    if row is not None:
        a += row * 8192
        b = a + 8192
    buf = bytearray()
    while len(buf) < b - a:
        here = a + len(buf)
        base = (here // 8388608) * 8388608 if D.is_dir() else 0
        with (D / str(base) if D.is_dir() else D).open("rb") as fp:
            fp.seek(here - base)
            part = fp.read(min(8388608, b - here))
        if not part:
            raise EOFError(k)
        buf.extend(part)
    if len(buf) != b - a:
        raise ValueError(k)
    return (
        torch.frombuffer(buf, dtype=torch.float32)
        .reshape(s["shape"] if row is None else (2048,))
        .to(dt)
    )


def load(prompt):
    global expert, W, emb, stats
    torch.set_num_threads(3)
    tok = sp.SentencePieceProcessor(model_file=os.environ["PI05_TOKENIZER"])
    ids = tok.encode(prompt, add_bos=True) + tok.encode("\n")
    emb = torch.stack(
        [read("paligemma_with_expert.paligemma.lm_head.weight", j) for j in ids]
    )[None].cuda() * math.sqrt(2048)
    print(prompt, ids, "cuda free bytes", torch.cuda.mem_get_info(), flush=True)
    stats = json.load(open("stats.json"))["norm_stats"]["actions"]
    expert = Expert(
        {
            k.removeprefix(e): read(k).cuda()
            for k in h
            if k.startswith((e, "action_", "time_mlp"))
        },
        dt,
    )
    W = {}
    for k in h:
        if k.startswith(p):
            t = read(k)
            if (
                k.startswith(p + "vision")
                or "projector" in k
                or any(
                    "layers." + str(i) + "." in k
                    for i in range(int(os.getenv("RESIDENT", "2")))
                )
            ):
                t = t.cuda()
            elif "layers.17.mlp." in k:
                continue
            else:
                t = t.pin_memory()
            W[k[len(p) :]] = t
    print("ready", torch.cuda.mem_get_info(), len(W), len(expert.w), flush=True)


def weight(k):
    return W[k].cuda(non_blocking=True)


def lin(x, k):
    return F.linear(
        x, weight(k + ".weight"), weight(k + ".bias") if k + ".bias" in W else None
    )


def vision(x):
    v = "vision_tower.vision_model."

    def ln(x, k):
        return F.layer_norm(
            x, (1152,), weight(k + ".weight"), weight(k + ".bias"), 1e-6
        )

    k = v + "embeddings.patch_embedding."
    x = F.conv2d(x, weight(k + "weight"), weight(k + "bias"), stride=14).flatten(
        2
    ).transpose(1, 2) + weight(v + "embeddings.position_embedding.weight")
    for i in range(27):
        k = v + f"encoder.layers.{i}."
        z = ln(x, k + "layer_norm1")
        q, r, s = [
            lin(z, k + "self_attn." + a + "_proj").view(-1, 256, 16, 72).transpose(1, 2)
            for a in "qkv"
        ]
        x = x + lin(
            F.scaled_dot_product_attention(q, r, s)
            .transpose(1, 2)
            .reshape(-1, 256, 1152),
            k + "self_attn.out_proj",
        )
        x = x + lin(
            F.gelu(lin(ln(x, k + "layer_norm2"), k + "mlp.fc1"), approximate="tanh"),
            k + "mlp.fc2",
        )
    return lin(ln(x, v + "post_layernorm"), "multi_modal_projector.linear").reshape(
        -1, 512, 2048
    )


def prefix(batch, save_hidden=False):
    imgs = np.stack(
        [
            np.asarray(Image.fromarray(x).resize((224, 224), Image.Resampling.BILINEAR))
            for pair in batch
            for x in pair
        ]
    )
    x = vision(
        (torch.tensor(imgs, device="cuda").permute(0, 3, 1, 2).float() / 127.5 - 1).to(
            dt
        )
    )
    x = torch.cat([x, emb.expand(len(batch), -1, -1)], 1)
    L = x.shape[1]
    cs = expert.positions(0, L)
    kv = []

    def norm(x, k):
        y = x.float()
        return (
            y
            * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
            * (1 + weight(k + ".weight").float())
        ).to(dt)

    for i in range(18):
        k = f"language_model.layers.{i}."
        z = norm(x, k + "input_layernorm")
        q, r, s = [
            lin(z, k + "self_attn." + a + "_proj")
            .view(len(batch), L, -1, 256)
            .transpose(1, 2)
            for a in "qkv"
        ]
        q, r = rope(q, cs), rope(r, cs)
        kv.append(torch.stack([r, s]))
        if i == 17:
            break
        x = x + lin(
            F.scaled_dot_product_attention(q, r, s, enable_gqa=True)
            .transpose(1, 2)
            .reshape(len(batch), L, 2048),
            k + "self_attn.o_proj",
        )
        z = norm(x, k + "post_attention_layernorm")
        m = k + "mlp."
        x = x + lin(
            F.gelu(lin(z, m + "gate_proj"), approximate="tanh") * lin(z, m + "up_proj"),
            m + "down_proj",
        )
    return (torch.stack(kv), z) if save_hidden else torch.stack(kv)


def noise(seeds):
    return torch.stack(
        [
            torch.randn(
                10,
                32,
                generator=torch.Generator(device="cuda").manual_seed(s),
                device="cuda",
            )
            for s in seeds
        ]
    )


def decode(z):
    a = z[:, :, :7].cpu().numpy()
    a = (a + 1) * 0.5 * (np.subtract(stats["q99"], stats["q01"]) + 1e-6) + stats["q01"]
    assert np.isfinite(a).all()
    return a
