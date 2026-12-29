"""Post-hoc cabinet #21 diagnostic. Excluded from the paired 45-trial estimate."""

import json
from pathlib import Path

import numpy as np
import torch
import policy as M
from adapt import for_eval, prompt_to
from deploy import Capture, StreamedPrefix, merged_models, promote, layers
from goal import save, sha
from merged_eval import init, pred
from tasks import Batch


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    arm = "joint-41"
    m = for_eval()
    m.select(arm)
    promote(M.W, 3)
    prompt_to("cabinet")
    pre = StreamedPrefix(M.W, 3)
    b = Batch("cabinet", 1)
    rows = []
    try:
        for merged in (False, True):
            if merged:
                m.w, M.W = merged_models(m, M.W)
                m.av = {}
                m.ad = {}
                pre.layers = layers(M.W)
            state = init("cabinet", b, 0, 21, arm)
            img = state["initial"]
            heights = []
            calls = []
            n = 0
            done = False
            graph = None
            while n < 300 and not done:
                seed = 3500000 + 21000 + n
                kv, z = pre([img])
                cond = m.apply_vlm(kv, z)
                x = M.noise([seed])
                if graph is None:
                    graph = Capture(m, x, cond)
                out = graph(x, cond)
                torch.testing.assert_close(out, m.draw(x, cond), atol=0, rtol=0)
                acts = M.decode(out)[0, :5]
                calls.append([n, sha(img), seed, sha(acts)])
                for act in acts:
                    o, _, done, _ = b.envs[0].step(act.tolist())
                    heights.append(float(o["akita_black_bowl_1_pos"][2]))
                    n += 1
                    if done:
                        break
                if not done and n < 300:
                    img = b.images(0)
            assert bool(done) == bool(b.envs[0].check_success()) == pred(b.envs[0])[2]
            row = dict(
                merged=merged,
                steps=n,
                success=bool(done),
                hashes=state["hashes"],
                calls=calls,
                height_m=heights,
            )
            print("diagnostic", merged, n, bool(done), max(heights), flush=True)
            rows.append(row)
            del graph
    finally:
        b.close()
    assert rows[0]["hashes"] == rows[1]["hashes"]
    save("bench/cabinet_probe.json", rows)


if __name__ == "__main__":
    main()
