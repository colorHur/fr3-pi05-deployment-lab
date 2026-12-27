"""Test transfer of the window weighting across held-out instructions and masks."""

from analyze_follow import predictions, read, write


def summarize(values):
    out = {}
    for condition, data in values.items():
        ref = predictions(data, "teacher")
        out[condition] = {}
        for tag, lo, hi in [("pair6", 0, 6), ("pair_rtc", 10, 32)]:

            def mse(name, data=data, ref=ref, lo=lo, hi=hi):
                sq = (predictions(data, name) - ref)[:, :, lo:hi].square()
                return sq.reshape(3, 4, 2, 8, hi - lo, 32).mean((1, 3, 4, 5))

            a, b = mse("pair"), mse(tag)

            def drop(x, y):
                return (1 - y / x) * 100

            out[condition][tag] = {
                "reference": float(a.mean()),
                "model": float(b.mean()),
                "reduction_pct": float(drop(a.mean(), b.mean())),
                "by_seed": drop(a.mean(1), b.mean(1)).tolist(),
                "by_source": dict(
                    zip(
                        ["quest", "pen"],
                        drop(a.mean(0), b.mean(0)).tolist(),
                        strict=True,
                    )
                ),
            }
    return out


if __name__ == "__main__":
    rows = summarize(read("probes-full"))
    write("transfer", rows)
    for key, row in rows.items():
        print(key, *[round(x["reduction_pct"], 2) for x in row.values()])
