"""One fresh dual-RGB request per sample. All model loading, warmup and captures excluded."""

import gc
import os
import time
from pathlib import Path

import numpy as np
import torch

import policy as M
from adapt import for_eval, prompt_to
from deploy import Capture, StreamedPrefix, merged_models, promote, layers
from goal import VAL, names, sha, save

DATA = Path(".")
N = 12
MB = 2**20


def measure(model, pixels, seed, prefetch=None, graph=None):
    torch.cuda.synchronize()
    start = time.perf_counter()
    kv, z = M.prefix([pixels], True) if prefetch is None else prefetch([pixels])
    conditioned = model.apply_vlm(kv, z)
    x = M.noise([seed])
    torch.cuda.synchronize()
    mid = time.perf_counter()
    y = model.draw(x, conditioned) if graph is None else graph(x, conditioned)
    torch.cuda.synchronize()
    end = time.perf_counter()
    actions = M.decode(y)
    torch.cuda.synchronize()
    stop = time.perf_counter()
    return dict(
        prefix_ms=(mid - start) * 1000,
        sample_ms=(end - mid) * 1000,
        total_ms=(stop - start) * 1000,
        decode_ms=(stop - end) * 1000,
        output=sha(actions),
        actions=actions[0].tolist(),
        obs=sha(pixels),
        seed=seed,
    )


def report(rows):
    for label in dict.fromkeys(r["variant"] for r in rows):
        pool = [r for r in rows if r["variant"] == label]
        print(
            label,
            len(pool),
            np.round(
                np.percentile(
                    [
                        [r[key] for key in ("prefix_ms", "sample_ms", "total_ms")]
                        for r in pool
                    ],
                    [50, 95],
                    axis=0,
                ),
                3,
            ).tolist(),
            flush=True,
        )


def get_cfg(model):
    return (model.w, M.W, model.ad, model.av)


def set_cfg(model, cfg):
    model.w, M.W, model.ad, model.av = cfg


def variants(model, kind):
    model.select(kind + "-41")
    cfg = get_cfg(model)
    hot = (*merged_models(model, M.W), {}, {})
    return cfg, hot


def get_pairs(task):
    return [np.load(DATA / "cache" / task / f"obs-{i}.npy") for i in VAL]


def session(model, choices, task, rows, loader=None, check_exact=False):
    prompt_to(task)
    pairs = get_pairs(task)
    graphs = {}
    tags = list(choices)
    for label, (cfg, streamed, graph) in choices.items():
        set_cfg(model, cfg)
        if streamed:
            loader.layers = layers(M.W)
        if graph:
            kv, z = loader([pairs[0]])
            kv = model.apply_vlm(kv, z)
            graphs[label] = Capture(model, M.noise([12]), kv)
            del kv, z
        for _ in range(2):
            measure(model, pairs[0], 9, loader if streamed else None, graphs.get(label))
    torch.cuda.reset_peak_memory_stats()
    for j in range(N):
        current = {}
        rotation = (j + list(names).index(task)) % len(tags)
        for label in tags[rotation:] + tags[:rotation]:
            cfg, streamed, graph = choices[label]
            set_cfg(model, cfg)
            if streamed:
                loader.layers = layers(M.W)
            r = measure(
                model,
                pairs[j % 3],
                71000 + j,
                loader if streamed else None,
                graphs.get(label),
            )
            r.update(
                variant=label,
                task=task,
                position=j,
                group_peak_mib=torch.cuda.max_memory_allocated() / MB,
            )
            rows.append(r)
            current[label] = r
        if check_exact:
            assert (
                len({current[k]["output"] for k in tags if "merged" not in k}) == 1
            ), (task, j)
            assert (
                current["fast_merged"]["output"] == current["resident_merged"]["output"]
            ), (task, j)
    print(
        task,
        "requests",
        len(rows),
        "peak MiB",
        torch.cuda.max_memory_allocated() / MB,
        flush=True,
    )


def compare_lora(model):
    normal = get_cfg(model)
    rows = []
    for kind in ["expert", "joint"]:
        cfg, hot = variants(model, kind)
        choices = {kind: (cfg, False, False), kind + "_merged": (hot, False, False)}
        for task in names:
            session(model, choices, task, rows)
            save("bench/merge_partial.json", rows)
        set_cfg(model, normal)
        del choices, cfg, hot
        torch.cuda.empty_cache()
    report(rows)
    save("bench/merge.json", rows)


def compare_prefix(model, count):
    # Two layers stayed resident in the baseline. Increase that count but keep the arithmetic.
    original = M.W.copy()
    promote(M.W, count)
    cfg, hot = variants(model, "joint")
    loader = StreamedPrefix(M.W, count)
    choices = {
        "control": ((model.w, original, model.ad, model.av), False, False),
        "resident": (cfg, False, False),
        "stream": (cfg, True, False),
        "fast": (cfg, True, True),
        "resident_merged": (hot, False, False),
        "fast_merged": (hot, True, True),
    }
    rows = []
    for task in names:
        session(model, choices, task, rows, loader, True)
        save("bench/prefix_partial.json", rows)
        gc.collect()
        torch.cuda.empty_cache()
    report(rows)
    save("bench/prefix.json", dict(resident=count, bytes=loader.bytes, rows=rows))


@torch.inference_mode()
def main():
    assert os.environ["RESIDENT"] == "2"
    torch.backends.cuda.matmul.allow_tf32 = False
    print(
        "device", torch.cuda.get_device_name(0), torch.cuda.mem_get_info(), flush=True
    )
    model = for_eval()
    if not Path("bench/merge.json").exists():
        compare_lora(model)
    gc.collect()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0] / MB
    count = min(7, 2 + int((free - 1000) / 211))
    count = int(os.environ.get("HOT", count))
    print("free", free, "resident", count, flush=True)
    assert 2 <= count <= 9
    compare_prefix(model, count)


if __name__ == "__main__":
    main()
