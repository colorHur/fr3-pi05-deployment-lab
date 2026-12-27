"""Show individual paired training seeds, including negative results."""

import numpy as np

from report import METRICS, NAMES, PAIRS, caption, jsonread, plt


def main():
    data = jsonread("outputs/stability.json")["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.1))
    fig.subplots_adjust(top=0.69, bottom=0.12, left=0.11, right=0.985, wspace=0.36)
    fig.text(
        0.035,
        0.90,
        "换一个训练种子，联合损失还能改善多少？",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.035,
        0.81,
        "每个圆点是一对同种子实验。深色短线为中位数。右侧为改善，左侧为退步。",
        fontsize=11,
    )
    rows = [data[t][s][k]["joint"] for s, t in PAIRS[:2] for k in METRICS]
    left = min(-3, min(min(r["paired_drop"]) for r in rows)) - 1
    right = max(5, max(max(r["paired_drop"]) for r in rows)) + 2
    for a, (s, t) in zip(ax, PAIRS[:2], strict=True):
        a.set_title(caption(s, t), weight="bold", color="#17334b", pad=11)
        a.axvline(0, color="#738592", linewidth=1)
        for i, k in enumerate(METRICS):
            r = data[t][s][k]["joint"]
            x = np.array(r["paired_drop"])
            y = np.linspace(-0.22, 0.22, len(x)) + i
            a.scatter(
                x,
                y,
                c=np.where(x >= 0, "#008780", "#c75a2d"),
                s=37,
                linewidth=0.5,
                edgecolors="white",
                zorder=2,
            )
            a.vlines(
                r["median"],
                i - 0.30,
                i + 0.30,
                color="#132f43",
                linewidth=2.2,
                zorder=3,
            )
            a.axhline(i + 0.5, color="#dbe4e9", lw=0.8)
        a.set_ylim(3.53, -0.52)
        a.set_xlim(left, right)
        a.set_yticks(range(4), NAMES)
        a.set_xlabel("相对逐点蒸馏的误差降幅（%）", color="#345065", labelpad=7)
        a.tick_params(length=0, pad=5)
        for spine in a.spines.values():
            spine.set_visible(False)
    fig.savefig("outputs/seeds.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
