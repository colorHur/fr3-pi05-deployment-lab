"""Merge BF16 adapters offline and overlap exact VLM layer copies with compute."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import policy as M
from adapt import alpha, rank
from expert import rope


def merged_models(model, language):
    """Return independent dictionaries sharing frozen tensors, never edit original weights."""
    expert_weights, vlm_weights = model.w.copy(), language.copy()
    for target, pair in model.ad.items():
        a, b = pair
        name = target + ".weight"
        base = expert_weights[name]
        expert_weights[name] = (base.float() + (b @ a) * (alpha / rank)).to(base.dtype)
    for target, (a, b) in model.av.items():
        name = f"language_model.layers.17.self_attn.{target}_proj.weight"
        base = vlm_weights[name]
        combined = (base.float() + (b @ a).to(base.device) * (alpha / rank)).to(
            base.dtype
        )
        vlm_weights[name] = combined if base.is_cuda else combined.pin_memory()
    return expert_weights, vlm_weights


def lang(i):
    return f"language_model.layers.{i}."


def needed(i, key):
    if i != 17:
        return True
    return key in (
        "input_layernorm.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
    )


def layers(weights):
    return [
        {
            key.removeprefix(lang(i)): x
            for key, x in weights.items()
            if key.startswith(lang(i)) and needed(i, key.removeprefix(lang(i)))
        }
        for i in range(18)
    ]


def promote(weights, count):
    for i in range(count):
        for key, tensor in list(weights.items()):
            if key.startswith(lang(i)) and not tensor.is_cuda:
                weights[key] = tensor.cuda(non_blocking=True)
    torch.cuda.synchronize()


class StreamedPrefix:
    """Two fixed staging slots. The compute stream releases a slot only after its last use."""

    def __init__(self, weights, resident):
        self.resident = resident
        self.layers = layers(weights)
        assert 2 <= resident <= 16
        for i, layer in enumerate(self.layers):
            assert all(
                x.is_cuda if i < resident else x.is_pinned() for x in layer.values()
            )
        self.bytes = sum(
            x.nbytes for layer in self.layers[resident:] for x in layer.values()
        )
        self.slots = [
            {k: torch.empty_like(v, device="cuda") for k, v in self.layers[0].items()}
            for _ in range(2)
        ]
        self.stream = torch.cuda.Stream()
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.released = [torch.cuda.Event() for _ in range(2)]
        self.busy = [False, False]
        self.stream.wait_stream(torch.cuda.current_stream())

    def stage(self, i):
        slot = i % 2
        with torch.cuda.stream(self.stream):
            if self.busy[slot]:
                self.stream.wait_event(self.released[slot])
            for key, cpu in self.layers[i].items():
                self.slots[slot][key].copy_(cpu, non_blocking=True)
            self.ready[slot].record(self.stream)

    def __call__(self, batch):
        # Queue both upcoming layers before vision. No reuse of an observation across requests.
        self.stage(self.resident)
        self.stage(self.resident + 1)
        imgs = np.stack(
            [
                np.asarray(
                    Image.fromarray(x).resize((224, 224), Image.Resampling.BILINEAR)
                )
                for pair in batch
                for x in pair
            ]
        )
        pixels = (
            torch.tensor(imgs, device="cuda").permute(0, 3, 1, 2).float() / 127.5 - 1
        ).to(M.dt)
        x = M.vision(pixels)
        x = torch.cat([x, M.emb.expand(len(batch), -1, -1)], 1)
        length = x.size(1)
        cs = M.expert.positions(0, length)
        kv = []

        def norm(x, w):
            y = x.float()
            return (
                y
                * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
                * (1 + w.float())
            ).to(M.dt)

        for i in range(18):
            slot = i % 2
            if i < self.resident:
                layer = self.layers[i]
            else:
                torch.cuda.current_stream().wait_event(self.ready[slot])
                layer = self.slots[slot]
            z = norm(x, layer["input_layernorm.weight"])

            def proj(c):
                w = layer[f"self_attn.{c}_proj.weight"]
                return F.linear(z, w).view(len(batch), length, -1, 256).transpose(1, 2)

            k, v = rope(proj("k"), cs), proj("v")
            kv.append(torch.stack([k, v]))
            if i != 17:
                q = rope(proj("q"), cs)
                y = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
                x = x + F.linear(
                    y.transpose(1, 2).reshape(len(batch), length, 2048),
                    layer["self_attn.o_proj.weight"],
                )
                z = norm(x, layer["post_attention_layernorm.weight"])
                act = F.gelu(
                    F.linear(z, layer["mlp.gate_proj.weight"]), approximate="tanh"
                )
                x = x + F.linear(
                    act * F.linear(z, layer["mlp.up_proj.weight"]),
                    layer["mlp.down_proj.weight"],
                )
            if i >= self.resident:
                self.released[slot].record()
                self.busy[slot] = True
                if i + 2 < 18:
                    self.stage(i + 2)
        return torch.stack(kv), z


class Capture:
    """Batch one, fixed prompt length; copy fresh KV and noise before each replay."""

    def __init__(self, model, x, kv):
        self.x, self.kv = x.clone(), kv.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.draw(self.x, self.kv)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.y = model.draw(self.x, self.kv)
        torch.cuda.synchronize()
        torch.testing.assert_close(self(x, kv), model.draw(x, kv), rtol=0, atol=0)

    def __call__(self, x, kv):
        assert x.shape == self.x.shape and kv.shape == self.kv.shape
        self.x.copy_(x)
        self.kv.copy_(kv)
        self.graph.replay()
        return self.y.clone()
