"""Paired single-request timings with a live, idle simulator and its EGL context."""

import gc
import torch
import policy as M
from adapt import for_eval
from benchmark import get_cfg, session, report
from deploy import StreamedPrefix, promote
from goal import names, save
from tasks import Batch
from merged_eval import init


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    m = for_eval()
    m.select("joint-41")
    ref = (m.w, M.W.copy(), m.ad, m.av)
    promote(M.W, 3)
    loader = StreamedPrefix(M.W, 3)
    b = Batch("cabinet", 1)
    try:
        init("cabinet", b, 0, 21, "joint-41")
        configs = {
            "scene_control": (ref, False, False),
            "scene_fast": (get_cfg(m), True, True),
        }
        rows = []
        for task in names:
            session(m, configs, task, rows, loader)
            gc.collect()
            torch.cuda.empty_cache()
        grouped = {}
        for r in rows:
            grouped.setdefault((r["task"], r["position"]), []).append(r)
        assert len(grouped) == 36
        for p, q in grouped.values():
            assert (p["seed"], p["output"], p["obs"]) == (
                q["seed"],
                q["output"],
                q["obs"],
            )
        report(rows)
        save(
            "bench/scene_latency.json", dict(resident=3, bytes=loader.bytes, rows=rows)
        )
    finally:
        b.close()


if __name__ == "__main__":
    main()
