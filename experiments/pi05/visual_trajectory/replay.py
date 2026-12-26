"""Paired benchmark on changing real prefixes, with CUDA Graph input and output copies."""

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from distill_heads import ReadoutExpert
from expert import read_weights


@torch.no_grad()
def main():
    m = ReadoutExpert(read_weights(), torch.bfloat16)
    m.head = None
    heads = torch.load("heads/71000.pt", map_location="cuda", weights_only=True)["pair"]
    kv = torch.load("prefix.pt", map_location="cpu", weights_only=True)
    indices = [24, 36, 30, 42, 72, 84, 78, 90]
    gen = torch.Generator().manual_seed(842)
    inputs = [
        (
            torch.randn(1, 50, 32, generator=gen).cuda(),
            kv[:, :, i : i + 1].contiguous().cuda(),
        )
        for i in indices
    ]
    del kv
    results = {"indices": indices, "seed": 71000, "timings": {}}
    methods = {
        "teacher": lambda x, k: m.sample(x, k, 10),
        "five": lambda x, k: m.sample(x, k, 5),
        "pair": lambda x, k: m.two(x, k, heads)[1],
    }
    buffers = {}
    for name, fn in methods.items():
        x, k = [a.clone() for a in inputs[0]]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                fn(x, k)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        start = perf_counter_ns()
        with torch.cuda.graph(graph):
            y = fn(x, k)
        torch.cuda.synchronize()
        results[name + "_capture_ms"] = (perf_counter_ns() - start) / 1e6
        buffers[name] = (x, k, graph, y)

    def replay(name, a, b):
        x, k, g, y = buffers[name]
        x.copy_(a)
        k.copy_(b)
        g.replay()
        return y.clone()

    times = {name + "_" + mode: [] for name in methods for mode in ("eager", "graph")}
    for name, fn in methods.items():
        for a, b in inputs:
            torch.testing.assert_close(fn(a, b), replay(name, a, b), rtol=0, atol=0)
        assert not torch.equal(replay(name, *inputs[0]), replay(name, *inputs[1]))
    work = [(key, mode) for key in methods for mode in ["eager", "graph"]]
    for i in range(36):
        a, b = inputs[i % len(inputs)]
        j = i % len(work)
        for key, mode in work[j:] + work[:j]:
            torch.cuda.synchronize()
            t = perf_counter_ns()
            if mode == "eager":
                methods[key](a, b)
            else:
                replay(key, a, b)
            torch.cuda.synchronize()
            times[key + "_" + mode].append((perf_counter_ns() - t) / 1e6)
    results["exact_checks"] = len(methods) * len(inputs)
    for k, v in times.items():
        results["timings"][k] = {
            "p50": float(np.median(v)),
            "p95": float(np.percentile(v, 95)),
            "raw_ms": v,
        }
        print(k, np.percentile(v, [50, 95]))
    Path("results/replay.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
