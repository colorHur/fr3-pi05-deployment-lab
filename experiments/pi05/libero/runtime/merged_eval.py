from tasks import *
from adapt import *
import time, sys
from PIL import Image
from deploy import merged_models

ARMS = ["joint-41"]
targets = ["plate_1", "flat_stove_1_cook_region", "wooden_cabinet_1_top_side"]


def pred(env):
    return [
        bool(env.env._eval_predicate(["on", "akita_black_bowl_1", name]))
        for name in targets
    ]


def output(task, arm, i):
    return Path("merged_results") / task / f"{arm}_{i:02}.json"


def init(task, b, j, i, arm):
    path = Path("config") / f"paired-{i:02}.json"
    for trial in range(10):
        b.start(j, i)
        env = b.envs[j]
        im = b.images(j)
        r = dict(initial=sha(b.states[i]), obs=sha(im), state=sha(env.get_sim_state()))
        assert path.is_file()
        if json.loads(path.read_text()) == r:
            break
        print("reset failed hash", task, arm, i, trial, r, flush=True)
    else:
        raise ValueError("unmatched initial states")
    assert not any(pred(env))
    return dict(
        task=task,
        arm=arm,
        i=i,
        steps=0,
        hashes=r,
        retries=trial,
        trace=[],
        calls=[],
        frames=[],
        t0=time.monotonic(),
        initial=im,
    )


def thumb(pair):
    return np.asarray(Image.fromarray(np.concatenate(pair, 1)).resize((320, 160)))


def run(m, b, task, arm):
    todo = [i for i in TEST if not output(task, arm, i).is_file()]
    if not todo:
        return
    assert arm == ARMS[0]
    digest = (
        None
        if arm == "base"
        else hashlib.sha256(Path("runs/" + arm + ".pt").read_bytes()).hexdigest()
    )
    if digest:
        assert digest == json.loads(Path("runs/" + arm + ".json").read_text())["sha256"]
    active = {}
    t0 = time.monotonic()
    batch = 0
    t.cuda.reset_peak_memory_stats()
    while todo or active:
        for j in range(len(b.envs)):
            if todo and j not in active:
                active[j] = init(task, b, j, todo.pop(0), arm)
        slots = sorted(active)
        rs = [active[j] for j in slots]
        imgs = [
            r.pop("initial") if r["steps"] == 0 else b.images(j)
            for j, r in zip(slots, rs)
        ]
        seeds = [3500000 + 1000 * r["i"] + r["steps"] for r in rs]
        t.cuda.synchronize()
        s0 = time.monotonic()
        kv, z = M.prefix(imgs, True)
        p = m.apply_vlm(kv, z)
        x = M.noise(seeds)
        acts = M.decode(m.draw(x, p))
        dt = time.monotonic() - s0
        del kv, z, p, x
        for j, r, im, se, a in zip(slots, rs, imgs, seeds, acts, strict=True):
            env = b.envs[j]
            if r["steps"] % 30 == 0:
                r["frames"].append(thumb(im))
            r["calls"].append(
                dict(
                    step=r["steps"],
                    sha=sha(im),
                    seed=se,
                    actions=a[:5].tolist(),
                    batch=len(rs),
                    batch_ms=round(1000 * dt, 3),
                )
            )
            for act in a[:5]:
                o, re, done, _ = env.step(act.tolist())
                r["steps"] += 1
                r["trace"].append(
                    dict(
                        eef=o["robot0_eef_pos"].tolist(),
                        bowl=o["akita_black_bowl_1_pos"].tolist(),
                        gripper=o["robot0_gripper_qpos"].tolist(),
                        done=bool(done),
                    )
                )
                if done:
                    break
            if done or r["steps"] >= 300:
                reached = pred(env)
                assert (
                    bool(done)
                    == bool(env.check_success())
                    == reached[list(names).index(task)]
                )
                r.update(
                    merged=True,
                    success=bool(done),
                    targets=reached,
                    seconds=time.monotonic() - r.pop("t0"),
                    peak=t.cuda.max_memory_allocated(),
                    weights=digest,
                )
                r["frames"].append(thumb(b.images(j)))
                out = output(task, arm, r["i"])
                Image.fromarray(np.concatenate(r.pop("frames"), 0)).save(
                    out.with_suffix(".jpg"), quality=87
                )
                save(out, r)
                del active[j]
                print(
                    "RESULT",
                    task,
                    arm,
                    r["i"],
                    r["steps"],
                    bool(done),
                    reached,
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )
        batch += 1
        if batch % 5 == 0:
            print(
                "batch",
                task,
                arm,
                batch,
                "remaining",
                len(todo) + len(active),
                "last",
                round(dt, 3),
                "elapsed",
                round(time.monotonic() - t0, 1),
                "peak",
                t.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
    print("COMPLETE", task, arm, round(time.monotonic() - t0, 1), flush=True)


@t.inference_mode()
def main():
    m = for_eval()
    m.select(ARMS[0])
    m.w, M.W = merged_models(m, M.W)
    m.ad = {}
    m.av = {}
    for task in names:
        (Path("merged_results") / task).mkdir(parents=True, exist_ok=True)
        prompt_to(task)
        if all(output(task, a, i).exists() for i in TEST for a in ARMS):
            continue
        b = Batch(task, int(os.getenv("LANES", "15")))
        try:
            for arm in ARMS:
                run(m, b, task, arm)
        finally:
            b.close()
        t.cuda.empty_cache()


if __name__ == "__main__":
    main()
