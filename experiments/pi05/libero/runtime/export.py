"""Audit local traces and reduce to per-episode facts. No images or model tensors exported."""

import sys, json, hashlib, math
from pathlib import Path
import numpy as np

dst = Path(sys.argv[1])
old = Path(".")
dst.mkdir(parents=True, exist_ok=True)
tasks = {"soup": 280, "drawer": 300, "bowl": 220}
arms = ["base"] + [
    f"{kind}-{seed}" for seed in (41, 42, 43) for kind in ["expert", "joint"]
]


def read(p):
    return json.loads(Path(p).read_text())


def write(f, x):
    (dst / (f + ".json")).write_text(json.dumps(x, indent=1, allow_nan=False) + "\n")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


weights = {"base": None}
train = {}
for a in arms:
    d = read(old / "runs" / (a + ".json"))
    if a != "base":
        weights[a] = digest(old / "runs" / (a + ".pt"))
        assert weights[a] == d["sha256"]
    train[a] = {
        "offline": {k: d["heldout"][k] for k in ["flow7", "mse7", "first5"]},
        "selected": d.get("best"),
        "peak_bytes": d.get("peak"),
        "parameter_count": d.get("trainable"),
        "weights_sha256": weights[a],
        "validation_curve": [[r["step"], r["flow7"]] for r in d.get("validation", [])],
    }
write("training", train)


def audit(root, split, keys, ids):
    report = {}
    done = 0
    for ix, k in enumerate(keys):
        report[k] = {}
        for i in ids:
            cfg = (
                f"paired-{i:02}.json"
                if split == "adapted"
                else f"paired-{k}-{i:02}.json"
            )
            group = []
            for arm in arms:
                folder = root / ("results" if split == "adapted" else "held_results")
                path = folder / k / f"{arm}_{i:02}.json"
                if not path.exists() and "--partial" in sys.argv:
                    continue
                x = read(path)
                n = x["steps"]
                ok = x["success"]
                calls = x["calls"]
                assert (
                    x["arm"] == arm
                    and x["task"] == k
                    and x["i"] == i
                    and x["weights"] == weights[arm]
                )
                assert (
                    x["hashes"] == read(root / "config" / cfg)
                    and x["hashes"]["obs"] == calls[0]["sha"]
                )
                assert (
                    n == len(x["trace"]) and 0 < n <= keys[k] and (ok or n == keys[k])
                )
                assert (
                    not any(y["done"] for y in x["trace"][:-1])
                    and x["trace"][-1]["done"] == ok
                )
                assert (
                    len(calls) == math.ceil(n / 5)
                    and path.with_suffix(".jpg").stat().st_size > 0
                )
                for step, c in enumerate(calls):
                    assert (
                        c["step"] == 5 * step
                        and c["seed"]
                        == (3500000 if split == "adapted" else 4300000 + ix * 100000)
                        + 1000 * i
                        + step * 5
                    )
                    assert (
                        np.shape(c["actions"]) == (5, 7)
                        and np.isfinite(c["actions"]).all()
                    )
                group.append([int(ok), n, x["retries"]])
                done += 1
            report[k][i] = group
    print(split, done)
    if "--partial" not in sys.argv:
        assert done == 315 == len(list(folder.glob("*/*.json")))
        write(
            split,
            {
                "arms": arms,
                "fields": ["success", "steps", "pre_inference_retries"],
                "tasks": report,
            },
        )


audit(old, "adapted", dict(plate=300, stove=300, cabinet=300), range(10, 25))
audit(Path("."), "heldout", tasks, range(5, 20))
if "--partial" in sys.argv:
    quit()
if not Path("bench/prefix.json").is_file():
    quit()
prefix = read("bench/prefix.json")
data = read("bench/merge.json") + prefix["rows"]
index = {}
for x in data:
    k = (x["task"], x["position"])
    row = index.setdefault(k, {})
    assert (
        x["seed"] == 71000 + k[1]
        and len(x["actions"]) == 10
        and x["variant"] not in row
    )
    assert (
        abs(x["total_ms"] - sum(x[k] for k in ("prefix_ms", "sample_ms", "decode_ms")))
        < 1e-5
    )
    act = np.asarray(x["actions"], dtype=np.float64)
    assert act.shape == (10, 7) and np.isfinite(act).all()
    assert hashlib.sha256(act.tobytes()).hexdigest() == x["output"]
    row[x["variant"]] = x
assert len(index) == 36
labels = list(next(iter(index.values())))
assert len(labels) == 10
rows = []
drifts = []
checks = []
for key, d in sorted(index.items()):
    assert set(d) == set(labels) and len({r["obs"] for r in d.values()}) == 1
    assert (
        len(
            {d[k]["output"] for k in ["joint", "control", "resident", "stream", "fast"]}
        )
        == 1
    )
    assert (
        len(
            {d[k]["output"] for k in ["joint_merged", "resident_merged", "fast_merged"]}
        )
        == 1
    )
    checks.append(
        [
            *key,
            d["joint"]["obs"],
            d["joint"]["seed"],
            *[d[l]["output"][:24] for l in labels],
        ]
    )
    rows.append(
        [
            *key,
            [
                [
                    round(d[l][k], 5)
                    for k in ("prefix_ms", "sample_ms", "decode_ms", "total_ms")
                ]
                for l in labels
            ],
        ]
    )
    for kind in ["expert", "joint"]:
        a, b = [np.array(d[k]["actions"]) for k in (kind, kind + "_merged")]
        drifts.append(
            [
                kind,
                *key,
                int(np.array_equal(a, b)),
                float(np.mean((a - b) ** 2)),
                float(abs(a - b).max()),
                int(((a[:, 6] > 0) != (b[:, 6] > 0)).sum()),
                float(np.mean((a[:5] - b[:5]) ** 2)),
            ]
        )
write(
    "latency",
    dict(
        resident=prefix["resident"],
        streamed_bytes=prefix["bytes"],
        group_peak_mib=max(r["group_peak_mib"] for r in prefix["rows"]),
        labels=labels,
        fields=["prefix", "sample", "decode", "total"],
        exact_checks=36,
        rows=rows,
    ),
)
write(
    "merge_drift",
    dict(
        fields=[
            "adapter",
            "task",
            "position",
            "exact",
            "mse",
            "max_abs",
            "grip_sign_flips",
            "executed_mse",
        ],
        rows=drifts,
    ),
)


write(
    "checks",
    dict(
        labels=labels,
        fields=[
            "task",
            "position",
            "obs_sha256",
            "seed",
            "first_24_hex_of_output_sha256_per_variant",
        ],
        rows=checks,
    ),
)

save = write
out = []
for task in ("plate", "stove", "cabinet"):
    for i in range(10, 25):
        path = Path(task) / f"joint-41_{i:02}.json"
        x = read(old / "results" / path)
        y = read(Path("merged_results") / path)
        assert (
            x["weights"] == y["weights"] and y["merged"] and x["hashes"] == y["hashes"]
        )
        assert y["i"] == i and y["arm"] == "joint-41" and y["task"] == task
        assert y["calls"][0]["sha"] == x["calls"][0]["sha"] == y["hashes"]["obs"]
        assert len(y["trace"]) == y["steps"] and y["success"] == y["trace"][-1]["done"]
        assert all(not v["done"] for v in y["trace"][:-1])
        assert y["success"] or y["steps"] == 300
        assert [c["seed"] for c in y["calls"]] == [
            3500000 + 1000 * i + j for j in range(0, y["steps"], 5)
        ]
        for c in y["calls"]:
            assert np.shape(c["actions"]) == (5, 7) and np.isfinite(c["actions"]).all()
        diff = np.subtract(x["calls"][0]["actions"], y["calls"][0]["actions"])
        out.append(
            [
                task,
                i,
                int(x["success"]),
                int(y["success"]),
                x["steps"],
                y["steps"],
                float(abs(diff).max()),
                y["retries"],
            ]
        )
print(
    "merged",
    len(out),
    sum(r[2] for r in out),
    sum(r[3] for r in out),
    "fail",
    [r for r in out if not r[3]],
    "avg steps",
    np.mean([r[5] - r[4] for r in out if r[2] and r[3]]),
)
save(
    "merged_episodes",
    dict(
        arm="joint-41",
        fields=[
            "task",
            "start",
            "before",
            "after",
            "before_steps",
            "after_steps",
            "max_first5_delta",
            "retries",
        ],
        rows=out,
    ),
)
if Path("bench/batch_probe.json").exists():
    result = read("bench/batch_probe.json")
    assert len(result["rows"]) == 9
    save("batch_probe", result)


write("diagnosis", read("bench/diagnosis.json"))


def summarize_case(src_before, src_after):
    pair = [read(p) for p in (src_before, src_after)]
    assert pair[0]["hashes"] == pair[1]["hashes"]
    result = []
    for merged, x in zip([False, True], pair):
        assert x["arm"] == "joint-41" and x["task"] == "cabinet" and x["i"] == 21
        height = [a["bowl"][2] for a in x["trace"]]
        result.append(
            dict(
                merged=merged,
                success=x["success"],
                steps=x["steps"],
                batch=[a["batch"] for a in x["calls"]],
                height_m=height,
            )
        )
    fixed = read("bench/cabinet_probe.json")
    for merged, x in zip([False, True], fixed, strict=True):
        assert x["merged"] == merged and x["hashes"] == pair[0]["hashes"]
        assert len(x["height_m"]) == x["steps"] and (x["success"] or x["steps"] == 300)
        assert [r[2] for r in x["calls"]] == list(
            range(3521000, 3521000 + x["steps"], 5)
        )
        assert x["calls"][0][1] == x["hashes"]["obs"]
    write(
        "cabinet_probe",
        dict(
            arm="joint-41",
            start=21,
            paired=result,
            batch_one=[
                dict(
                    merged=r["merged"],
                    success=r["success"],
                    steps=r["steps"],
                    height_m=r["height_m"],
                    graph_checks=len(r["calls"]),
                )
                for r in fixed
            ],
        ),
    )


summarize_case(
    old / "results/cabinet/joint-41_21.json",
    Path("merged_results/cabinet/joint-41_21.json"),
)


def scene_results():
    measured = read("bench/scene_latency.json")
    order = ["scene_control", "scene_fast"]
    rows = {}
    for x in measured["rows"]:
        key = (x["task"], x["position"])
        assert x["variant"] in order and x["variant"] not in rows.setdefault(key, {})
        rows[key][x["variant"]] = x
    assert len(rows) == 36
    table = []
    fields = ["prefix_ms", "sample_ms", "decode_ms", "total_ms"]
    for key, values in sorted(rows.items()):
        a, b = [values[k] for k in order]
        for field in ("obs", "seed", "output"):
            assert a[field] == b[field]
        assert a["seed"] == 71000 + key[1]
        for v in (a, b):
            assert (
                hashlib.sha256(
                    np.asarray(v["actions"], dtype=np.float64).tobytes()
                ).hexdigest()
                == v["output"]
            )
        table.append(
            [
                *key,
                [[round(v[f], 5) for f in fields] for v in (a, b)],
                a["output"][:24],
                b["output"][:24],
            ]
        )
    write(
        "scene_latency",
        dict(
            resident=measured["resident"],
            streamed_bytes=measured["bytes"],
            group_peak_mib=max(r["group_peak_mib"] for r in measured["rows"]),
            labels=order,
            fields=["prefix", "sample", "decode", "total"],
            rows=table,
        ),
    )


scene_results()
