"""Produce the two report figures without model weights or GPU."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK SC",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "font.size": 11,
        "text.color": "#193344",
        "ytick.color": "#263e4e",
        "xtick.color": "#263e4e",
        "axes.titleweight": "bold",
        "axes.titlecolor": "#16334b",
    }
)
root = Path("results2")


def data(k):
    return json.loads((root / (k + ".json")).read_text())


def chart(axes, groups, names, colors, labels, limits, fmt):
    x = np.arange(len(labels))
    for j, (vals, name, c) in enumerate(zip(groups, names, colors, strict=True)):
        h = 0.75 / len(groups)
        bars = axes.barh(
            x + (j - (len(groups) - 1) / 2) * h, vals, h * 0.9, color=c, label=name
        )
        axes.bar_label(bars, fmt=fmt, fontsize=9, padding=3)
    axes.set_yticks(x, labels)
    axes.set_xlim(*limits)
    axes.tick_params(length=0, pad=6)
    axes.set_xticks([])
    axes.invert_yaxis()
    axes.axvline(0, color="#89a0ae", lw=0.8)
    if len(names) > 1:
        axes.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.035),
            ncol=len(names),
            frameon=False,
            fontsize=10,
        )


def structure(title, sub):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.15, top=0.73, wspace=0.32)
    fig.text(0.035, 0.915, title, weight="bold", fontsize=17)
    fig.text(0.035, 0.845, sub, fontsize=11, color="#455c70")
    return fig, axs


def main():
    fig, axs = structure(
        "训练时强调哪一段，哪一段的误差就更低吗？",
        "相对均匀差分蒸馏的 MSE 降幅（%）  ·  正值为改善，负值为退步  ·  32 个内部通道，3 个训练种子",
    )
    for ax, (split, title) in zip(
        axs,
        [("late", "原后段  /  48 帧"), ("middle", "新增中段  /  16 帧")],
        strict=True,
    ):
        ax.set_title(title)
        chart(
            ax,
            [
                [
                    data("windows")[split][k + "_32"][m]["drop_pct"]
                    for k in ("front6", "rtc", "all")
                ]
                for m in ("pair6", "pair_rtc")
            ],
            ["前 6 步加权", "第 11–32 步加权"],
            ["#007d80", "#cb692e"],
            ["第 1–6 步", "第 11–32 步", "全部 50 步"],
            (-9.4, 13.3),
            "%+.2f",
        )
    fig.savefig(root / "windows.png", dpi=160)
    plt.close(fig)
    fig, axs = structure(
        "模型响应有多大，学生能保留多少？",
        "同一帧、同一噪声成对比较  ·  左图看教师动作变化，右图看学生与教师的响应差距  ·  全部 50 步",
    )
    d = data("contrast")
    rows = [
        d[k]["all"]
        for k in (
            "open_close",
            "close_shut",
            "put_place",
            "drawer",
            "background",
            "drawer_interaction",
        )
    ]
    labels = [
        "open / close",
        "close / shut",
        "put / place",
        "抽屉遮挡",
        "背景遮挡",
        "抽屉 × 指令",
    ]
    axs[0].set_title("教师响应 RMS")
    chart(
        axs[0],
        [[r["teacher_rms"] for r in rows]],
        ["教师"],
        ["#17617b"],
        labels,
        (0, 0.034),
        "%.5f",
    )
    axs[1].set_title("响应相对误差，越低越好")
    chart(
        axs[1],
        [[r[k]["relative_error"] for r in rows] for k in ("two", "pair6", "five")],
        ["原生两步", "前 6 步加权两步", "原生五步"],
        ["#96aabc", "#007d80", "#cb692e"],
        labels,
        (0, 1.05),
        "%.3f",
    )
    fig.savefig(root / "interventions.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
