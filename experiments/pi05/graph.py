"""Paired CUDA Graph vs eager test. Inputs change, buffers remain stationary."""

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from experiment import Corrector
from expert import Expert, read_weights, synthetic


@torch.no_grad()
def run(path, prefix=64):
    weights = read_weights()
    device = torch.cuda.get_device_name()
    model = Expert(weights, torch.bfloat16)
    del weights
    student = Corrector().cuda()
    student.load_state_dict(
        torch.load(path / "correction.pt", map_location="cuda", weights_only=True)
    )
    result = {}
    for n in (10, 2):
        inputs = [
            (x, k.bfloat16())
            for x, k in (synthetic(7080 + i, 1, prefix) for i in range(5))
        ]

        def plain(x, k, n=n):
            y = model.sample(x, k, n)
            return student(x, y) if n == 2 else y

        buf_x, buf_k = [a.clone() for a in inputs[0]]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                plain(buf_x, buf_k)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        t = perf_counter_ns()
        with torch.cuda.graph(g):
            target = plain(buf_x, buf_k)
        torch.cuda.synchronize()
        capture = (perf_counter_ns() - t) / 1e6

        def replay(x, k, buf_x=buf_x, buf_k=buf_k, g=g, target=target):
            buf_x.copy_(x)
            buf_k.copy_(k)
            g.replay()
            return target.clone()

        for x, k in inputs:
            a = plain(x, k)
            b = replay(x, k)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert not torch.equal(plain(*inputs[0]), plain(*inputs[1]))
        times = {"eager": [], "graph": []}
        work = [("eager", plain), ("graph", replay)]
        torch.cuda.synchronize()
        for i in range(30):
            x, k = inputs[i % len(inputs)]
            for name, f in work[:: (-1 if i % 2 else 1)]:
                t = perf_counter_ns()
                f(x, k)
                torch.cuda.synchronize()
                times[name].append((perf_counter_ns() - t) / 1e6)
        result[str(n)] = {
            "prefix": prefix,
            "device": device,
            "correction": n == 2,
            "identical_inputs_checked": len(inputs),
            "capture_ms": capture,
            "raw_ms": times,
            "p50_p95_ms": {
                k: np.percentile(v, [50, 95]).tolist() for k, v in times.items()
            },
        }
        print(n, result[str(n)]["p50_p95_ms"])
        (path / ("graph.json" if prefix == 64 else f"graph-{prefix}.json")).write_text(
            json.dumps(result, indent=2)
        )
        del replay, work, f, g, target
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 64)
