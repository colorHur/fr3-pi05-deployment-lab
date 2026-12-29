from adapt import *
import random, time, sys, gc

t.backends.cuda.matmul.allow_tf32 = True


def files(ids):
    return [
        Path("cache") / k / f"{i}-{j}.pt"
        for k in names
        for i in ids
        for j in range(3 if i in TRAIN else 2)
    ]


def batch(f):
    return [
        x.cuda(non_blocking=True)
        for x in t.load(f, weights_only=True, mmap=True, map_location="cpu")
    ]


def flow(m, kv, z, y, seed):
    gen = t.Generator(device="cuda").manual_seed(seed)
    eps = t.randn(y.shape, generator=gen, device="cuda")
    ts = t.rand(len(y), device="cuda", generator=gen).pow(2 / 3) * 0.999 + 0.001
    x = ts[:, None, None] * eps + (1 - ts[:, None, None]) * y
    v = m.velocity(x, m.apply_vlm(kv, z), m.cond(ts), True)
    err = (v - (eps - y)).square()
    return err.mean(), err[:, :, :7].mean()


@t.no_grad()
def val(m, sample=False):
    rows = []
    for j, f in enumerate(files(VAL)):
        kv, z, y = batch(f)
        losses = (
            t.stack(
                [t.stack(flow(m, kv, z, y, 840000 + 100 * r + j)) for r in range(2)]
            )
            .mean(0)
            .tolist()
        )
        row = {"file": str(f), "flow32": losses[0], "flow7": losses[1]}
        if sample:
            noise = M.noise([980000 + j * 10 + i for i in range(len(y))])
            err = m.draw(noise, m.apply_vlm(kv, z))[:, :, :7] - y[:, :, :7]
            row.update(
                mse7=err.square().mean().item(),
                first5=err[:, :5].square().mean().item(),
            )
        rows.append(row)
    return {
        **{k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "file"},
        "rows": rows,
    }


def snap(m, step, arm):
    p = Path("runs/" + arm + ".pt")
    t.save(
        dict(
            step=step,
            ad={k: [p.detach().cpu() for p in ab] for k, ab in m.ad.items()},
            av={k: [p.detach().cpu() for p in ab] for k, ab in m.av.items()},
        ),
        p.with_suffix(".temp"),
    )
    p.with_suffix(".temp").replace(p)


def train(m, kind, seed, steps=500):
    arm = f"{kind}-{seed}"
    if Path("runs/" + arm + ".json").exists():
        return
    tt = time.monotonic()
    m.setup(kind, seed)
    rng = random.Random(seed)
    ps = m.params()
    opt = t.optim.AdamW(ps, lr=1e-4, weight_decay=0.01, fused=True)
    t.cuda.reset_peak_memory_stats()
    order = []
    losses = []
    hist = []
    best = float("inf")
    for step in range(1, steps + 1):
        if not order:
            order = files(TRAIN)
            rng.shuffle(order)
        f = order.pop()
        kv, z, y = batch(f)
        opt.zero_grad(set_to_none=True)
        loss, l7 = flow(m, kv, z, y, seed * 100000 + step)
        loss.backward()
        if step in [1, 10]:
            assert all(p.grad is not None and t.isfinite(p.grad).all() for p in ps)
            gn = [b.grad.norm().item() for a, b in m.av.values()]
            assert all(x > 0 for x in gn)
            print(arm, step, loss.item(), l7.item(), "VLM gradients", gn, flush=True)
        norm = t.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append([loss.item(), l7.item(), norm.item()])
        del kv, z, y, loss, l7
        if step % 25 == 0:
            print(
                arm,
                step,
                "train",
                np.round(np.mean(losses[-25:], axis=0), 6),
                "secs",
                round(time.monotonic() - tt, 1),
                "peak",
                t.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
        if step % 100 == 0:
            current = val(m)
            hist.append(dict(step=step, **current))
            print("val", arm, step, current["flow7"], current["flow32"], flush=True)
            if current["flow7"] < best:
                best = current["flow7"]
                selected = step
                snap(m, step, arm)
    m.select(arm)
    out = val(m, True)
    assert out["flow7"] == best or abs(out["flow7"] - best) < 1e-6
    res = dict(
        arm=arm,
        seed=seed,
        rank=rank,
        alpha=alpha,
        lr=1e-4,
        steps=steps,
        batch_size=8,
        trainable=sum(v.numel() for v in ps),
        loss=losses,
        validation=hist,
        best=selected,
        heldout=out,
        seconds=time.monotonic() - tt,
        peak=t.cuda.max_memory_allocated(),
        sha256=hashlib.sha256(Path("runs/" + arm + ".pt").read_bytes()).hexdigest(),
    )
    save("runs/" + arm + ".json", res)
    print(
        "DONE",
        arm,
        selected,
        best,
        out["mse7"],
        out["first5"],
        res["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    m = getmodel()
    m.setup("base", 0)
    if not Path("runs/base.json").exists():
        out = val(m, True)
        print("base", out["flow7"], out["mse7"], out["first5"])
        save("runs/base.json", dict(heldout=out))
    for seed in SEEDS:
        for kind in ["expert", "joint"]:
            train(m, kind, seed)
            gc.collect()
