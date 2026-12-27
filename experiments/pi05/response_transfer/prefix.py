"""Offline, layer-streamed PaliGemma prefix for single-camera pi05_base probes."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache, GemmaConfig, SiglipVisionConfig
from transformers.models.gemma.modeling_gemma import GemmaDecoderLayer
from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer

from expert import rope
from fetch_inputs import phrase
from fetch_vlm import PREFIX, REV, ROOT, intervals

HEAD = json.loads(Path("header.json").read_text())
PARTS = intervals(HEAD)
VISION = "vision_tower.vision_model."
MEDIA = {
    "quest": "f7ff78d231611f5e8f24673cafa7337efe6070c8f0636daca531f0ce77e0b1da",
    "pen": "ebac047eeac507399741cf8718ef48bb921a8d3028b344a87297e3c78c8c32c4",
}


def tensor(name):
    info = HEAD[PREFIX + name]
    left, right = info["data_offsets"]
    assert info["dtype"] == "F32"
    buf = bytearray()
    for a, b in PARTS:
        if a >= right or b <= left:
            continue
        with (ROOT / f"{a}.bin").open("rb") as f:
            f.seek(max(left, a) - a)
            buf.extend(f.read(min(b, right) - max(a, left)))
    if len(buf) != right - left:
        raise OSError(name)
    return torch.frombuffer(buf, dtype=torch.float32).view(info["shape"]).cuda()


def block(ctor, prefix):
    with torch.device("meta"):
        m = ctor()
    state = {k: tensor(prefix + k) for k in m.state_dict()}
    m.load_state_dict(state, assign=True, strict=True)
    # Nonpersistent rotary buffers must be initialized on a real device.
    if hasattr(m, "self_attn") and hasattr(m.self_attn, "rotary_emb"):
        rotary = m.self_attn.rotary_emb
        m.self_attn.rotary_emb = type(rotary)(
            dim=256, max_position_embeddings=8192, base=10000, device="cuda"
        ).cuda()
    return m.eval()


def prepare():
    imgs, info = [], []
    for name, digest in MEDIA.items():
        path = Path(name + ".mp4")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(path)
        cap = cv2.VideoCapture(str(path))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        # Block both sources in time, leaving the middle 30% unused.
        select = {
            int(t * count): split
            for split, lo in [("train", 0.01), ("test", 0.65)]
            for t in np.linspace(lo, lo + 0.34, 24)
        }
        for i in range(count):
            if not cap.grab():
                raise OSError(i)
            if i not in select:
                continue
            ok, f = cap.retrieve()
            if not ok:
                raise OSError(i)
            if name == "quest":
                f = f[:540]  # remove caption strip
            f = (
                torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                .permute(2, 0, 1)
                .float()
                / 255
            )
            h, w = f.shape[1:]
            hh, ww = int(224 * h / max(h, w)), int(224 * w / max(h, w))
            small = F.interpolate(
                f[None], size=(hh, ww), mode="bilinear", align_corners=False
            )[0]
            top, left = (224 - hh) // 2, (224 - ww) // 2
            img = F.pad(small, (left, 224 - ww - left, top, 224 - hh - top)) * 2 - 1
            imgs.append(img)
            info.append(
                {"source": name, "frame": i, "seconds": i / fps, "split": select[i]}
            )
        cap.release()
    assert len(info) == 96
    # Corresponding pixel checks are descriptive only, not independence tests.
    pixels = torch.stack(imgs).flatten(1)
    splits = [r["split"] for r in info]
    dist = torch.cdist(
        pixels[[s == "train" for s in splits]], pixels[[s == "test" for s in splits]]
    ) / math.sqrt(pixels.size(1))
    if dist.min() < 1e-5:
        raise ValueError("Duplicate selected image")
    imgs.extend([torch.zeros_like(img), imgs[0]])
    return torch.stack(imgs), {
        "frames": info,
        "min_train_test_pixel_rms": float(dist.min()),
        "sha256": MEDIA,
        "revision": REV,
    }


def vision(x):
    cfg = SiglipVisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        image_size=224,
        patch_size=14,
    )

    def get(name):
        return tensor(VISION + name)

    stem = "embeddings.patch_embedding."
    x = (
        F.conv2d(x.cuda(), get(stem + "weight"), get(stem + "bias"), stride=14)
        .flatten(2)
        .transpose(1, 2)
    )
    x = x + get("embeddings.position_embedding.weight")
    for i in range(27):
        layer = block(lambda: SiglipEncoderLayer(cfg), VISION + f"encoder.layers.{i}.")
        x = torch.cat([layer(t, None)[0] for t in x.split(4)])
        del layer
        if i % 6 == 0:
            print("vision", i, float(x.std()))
    x = F.layer_norm(
        x, (1152,), get("post_layernorm.weight"), get("post_layernorm.bias"), 1e-6
    )
    return F.linear(
        x,
        tensor("multi_modal_projector.linear.weight"),
        tensor("multi_modal_projector.linear.bias"),
    )


def first_check(t, m, cache, hidden, pos):
    # Independent path, including rotation and explicit 1/sqrt(256) scaling.
    def norm(x, w):
        return F.rms_norm(x, (2048,), w.float() + 1, eps=1e-6)

    u = norm(t, m.input_layernorm.weight)
    q, k, v = [
        getattr(m.self_attn, s + "_proj")(u).view(*u.shape[:2], -1, 256).transpose(1, 2)
        for s in "qkv"
    ]
    phase = (
        pos[0, :, None] * (10000.0 ** (-torch.arange(128, device=t.device) / 128))
    ).repeat(1, 2)
    cs = (phase.cos(), phase.sin())
    q, k = rope(q, cs), rope(k, cs)
    att = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    y = t + m.self_attn.o_proj(att.transpose(1, 2).reshape_as(t))
    z = norm(y, m.post_attention_layernorm.weight)
    y = y + m.mlp.down_proj(
        F.gelu(m.mlp.gate_proj(z), approximate="tanh") * m.mlp.up_proj(z)
    )
    rel = [
        float((a - b).norm() / b.norm())
        for a, b in zip((k, v, y), (*cache[0], hidden), strict=True)
    ]
    assert max(rel) < 1e-4, rel
    return rel


def language(images, report, limit=18, token_rows=None):
    ids = phrase()

    def row(i):
        return torch.frombuffer(
            bytearray(Path(f"tokrows/{i}.bin").read_bytes()), dtype=torch.float32
        )

    if token_rows is None:
        emb = torch.stack([row(i) for i in ids]).cuda() * math.sqrt(2048)
    else:
        assert len(token_rows) == len(images) and {len(q) for q in token_rows} == {
            len(ids)
        }
        vocab = sorted({i for row_ids in token_rows for i in row_ids})
        table = torch.stack([row(i) for i in vocab])
        index = torch.tensor([[vocab.index(i) for i in q] for q in token_rows])
        emb = table[index].cuda() * math.sqrt(2048)
    x = torch.cat((images.cuda(), emb.expand(len(images), -1, -1)), 1)
    cfg = GemmaConfig(
        hidden_size=2048,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=256,
        intermediate_size=16384,
        hidden_activation="gelu_pytorch_tanh",
        num_hidden_layers=18,
    )
    pos = torch.arange(x.shape[1], device="cuda")[None]
    report.update(
        prompt_token_ids=ids,
        valid_prefix_tokens=x.shape[1],
        precision="FP32 prefix -> BF16 KV",
    )
    # All prefix tokens are valid and mutually visible. No autoregressive mask.
    result = torch.empty((limit, 2, len(x), 1, x.shape[1], 256), dtype=torch.bfloat16)
    for i in range(limit):
        layer = block(
            lambda: GemmaDecoderLayer(cfg, layer_idx=0), f"language_model.layers.{i}."
        )
        parts = []
        offset = 0
        for t in x.split(4):
            cache = DynamicCache()
            out = layer(
                t,
                attention_mask=None,
                position_ids=pos,
                past_key_value=cache,
                use_cache=True,
            )[0]
            if i == 0 and offset == 0:
                report["first_block_rel_l2_k_v_x"] = first_check(
                    t, layer, cache, out, pos
                )
            result[i, :, offset : offset + len(t)].copy_(torch.stack(cache[0]))
            parts.append(out)
            offset += len(t)
        x = torch.cat(parts)
        del layer, parts
        print("language", i, float(x.std()), flush=True)
    return result


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["vision", "smoke", "full"])
    args = p.parse_args()
    start = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.stage == "vision":
        x, report = prepare()
        images = vision(x)
        assert torch.isfinite(images).all()
        torch.save(images.cpu(), "images.pt")
        report["vision_s"] = time.monotonic() - start
        report["vision_peak_MiB"] = torch.cuda.max_memory_allocated() / 2**20
        Path("results/frames.json").write_text(json.dumps(report, indent=2))
        print(images.shape, report["vision_s"], report["vision_peak_MiB"])
    else:
        images = torch.load("images.pt", weights_only=True)
        report = {}
        full = args.stage == "full"
        result = language(images if full else images[:4], report, 18 if full else 1)
        assert torch.isfinite(result).all()
        report.update(
            language_s=time.monotonic() - start,
            language_peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            shape=list(result.shape),
        )
        print(
            report["first_block_rel_l2_k_v_x"],
            report["language_s"],
            report["language_peak_MiB"],
        )
        if full:
            report["duplicate_max_abs"] = float(
                (result[:, :, 0] - result[:, :, -1]).abs().max()
            )
            report["duplicate_rel_l2"] = float(
                (result[:, :, 0].float() - result[:, :, -1].float()).norm()
                / result[:, :, 0].float().norm()
            )
            assert report["duplicate_rel_l2"] < 0.002
            torch.save(result[:, :, :-1].contiguous(), "prefix.pt")
            Path("results/prefix.json").write_text(
                json.dumps(report, indent=2, allow_nan=False)
            )


if __name__ == "__main__":
    main()
