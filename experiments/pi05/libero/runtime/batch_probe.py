"""Does batch shape change a fixed observation? Recompute the recorded first prefix and separate action dependence."""

import json
from pathlib import Path
import numpy as np
import torch as t
import policy as M
from adapt import for_eval, prompt_to
from held_tasks import Batch, TASKS
from goal import sha, save


@t.inference_mode()
def main():
    prev, now = json.loads(
        Path(__file__).with_name("drawer-reference.json").read_text()
    )
    first, second = prev["calls"][0], now["calls"][0]
    seed = first["seed"]
    assert seed == second["seed"] and first["obs"] == second["sha"]
    assert prev["initial"] == now["hashes"]["initial"]
    batch = Batch("drawer", 1)
    for _ in range(10):
        batch.start(0, 6)
        img = batch.images(0)
        if sha(img) == second["sha"]:
            break
    assert sha(img) == second["sha"]
    batch.close()
    m = for_eval()
    prompt_to("drawer", TASKS["drawer"][1].replace("_", " "))
    cache = {}
    obs = dict(
        seed=seed,
        sha=sha(img),
        old_batch=first["batch"],
        new_batch=second["batch"],
        old_success=prev["success"],
        new_success=now["success"],
        old_steps=prev["steps"],
        new_steps=now["steps"],
        observed_max=float(
            np.abs(np.array(first["act"]) - np.array(second["actions"])).max()
        ),
    )
    for n in (1, 8, 15):
        buf = M.prefix([img] * n)
        assert t.equal(buf[:, :, 0], buf[:, :, 1 if n > 1 else 0])
        cache[n] = buf[:, :, :1].contiguous().clone()
        del buf

    def sample(kv, b):
        x = M.noise([seed] * b)
        k = kv.expand(-1, -1, b, -1, -1, -1).contiguous()
        a = M.decode(m.draw(x, k))[0, :5]
        return a

    table = {}
    for p in cache:
        for b in (1, 8, 15):
            a = sample(cache[p], b)
            assert np.array_equal(a, sample(cache[p], b))
            table[p, b] = a
    rows = []
    for (p, b), a in table.items():
        rows.append(
            dict(
                prefix_batch=p,
                action_batch=b,
                kv_rel=float(
                    (cache[p].float() - cache[8].float()).norm()
                    / cache[8].float().norm()
                ),
                vs8_max=float(abs(a - table[8, 8]).max()),
                vs15_max=float(abs(a - table[15, 15]).max()),
                vs_old=float(abs(a - np.array(first["act"])).max()),
                vs_new=float(abs(a - np.array(second["actions"])).max()),
            )
        )
    print(obs, rows, flush=True)
    save("bench/batch_probe.json", dict(observation=obs, rows=rows))


if __name__ == "__main__":
    main()
