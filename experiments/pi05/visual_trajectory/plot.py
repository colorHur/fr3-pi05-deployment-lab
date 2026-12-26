"""Draw the two scientific figures from saved metrics, without accessing the model."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if font.is_file():
    # Use Simplified Chinese where available.
    plt.rcParams["font.family"] = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "DejaVu Sans",
    ]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "font.size": 11,
        "axes.unicode_minus": False,
        "text.color": "#17314a",
        "axes.labelcolor": "#17314a",
        "xtick.color": "#36536b",
        "ytick.color": "#36536b",
    }
)
blue = "#215e9c"
green = "#00877b"
gray = "#8a9baa"
orange = "#d57730"


def read(key):
    return json.loads(Path(f"results/{key}.json").read_text())


def figure(title, subtitle):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.7))
    fig.subplots_adjust(top=0.71, left=0.075, right=0.97, wspace=0.28, bottom=0.17)
    fig.text(0.055, 0.9, title, fontsize=18, fontweight="bold")
    fig.text(0.055, 0.815, subtitle, fontsize=11, color="#51687c")
    for ax in axs:
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    return fig, axs


def trajectory():
    z = read("trajectory")["groups"]["all"]
    fig, axs = figure(
        "时间压缩后，轨迹还能还原到什么程度？",
        "186 个真实验证窗口  /  误差相对原预测  /  夹爪单独保留  /  纵轴为对数刻度",
    )
    for ax, key, title in zip(
        axs,
        ["pos_mm", "rot_mrad"],
        ["位置轨迹 RMSE (mm)", "旋转测地距离 RMSE (mrad)"],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=13, pad=10)
        for m, c, label in [
            ("dct", blue, "固定 DCT"),
            ("point", gray, "逐步损失"),
            ("lie", green, "轨迹损失 + SO(3)"),
        ]:
            y = [z[f"k{k}_{m}"][key]["rmse"] for k in [2, 4, 8]]
            ax.plot([2, 4, 8], y, "o-", lw=2.3, color=c, label=label)
        ax.set_xticks([2, 4, 8])
        ax.set_yscale("log")
        ax.set_xlabel("每轴保留的系数个数")
        ax.yaxis.set_major_locator(
            matplotlib.ticker.FixedLocator(
                [0.03, 0.05, 0.1, 0.2, 0.5, 1, 1.5]
                if key == "rot_mrad"
                else [0.03, 0.05, 0.1, 0.2, 0.5]
            )
        )
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(which="both", length=0)
        ax.grid(axis="y", color="#e2e9ee")
        ax.legend(frameon=False, fontsize=10)
    fig.savefig("results/trajectory.png", dpi=168)


def visual():
    s = read("summary")["all"]
    fig, axs = figure(
        "两步学生能否保留十步教师的视觉反应？",
        "48 个留出画面  /  每帧 4 份噪声  /  每对画面共享初始噪声  /  蒸馏结果取 3 个训练种子的均值",
    )
    keys = ["two", "five", "random", "gray", "forced", "point", "path", "pair"]
    names = [
        "原生两步",
        "原生五步",
        "随机 KV",
        "灰图 KV",
        "教师中点",
        "学生中点",
        "累计损失",
        "成对差分",
    ]
    for ax, field, title in zip(
        axs,
        ["mse", "delta_rel"],
        ["内部动作 MSE  ·  越低越好", "换帧响应相对误差  ·  越低越好"],
        strict=True,
    ):
        a = np.array([s[k][field] for k in keys])
        ax.set_title(title, loc="left", fontsize=13, pad=12)
        colors = [gray, gray, orange, orange, blue, green, blue, blue]
        ax.set_yticks(np.arange(len(a)), names)
        ax.set_ylim(len(a) - 0.5, -0.5)
        if field == "mse":
            ax.set_title(
                "内部动作 MSE  ·  对数轴，越低越好", loc="left", fontsize=13, pad=12
            )
            ax.set_xscale("log")
            ax.set_xlim(0.75 * a.min(), a.max() * 7)
            for j, x in enumerate(a):
                ax.hlines(j, 0.75 * a.min(), x, color=colors[j], lw=2.6)
                ax.scatter(x, j, s=42, color=colors[j])
                ax.annotate(
                    f"{x:.6f}",
                    (x, j),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=10,
                )
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.tick_params(axis="x", labelsize=9)
            ax.grid(axis="x", color="#e2e9ee")
        else:
            ax.barh(np.arange(len(a)), a, color=colors, height=0.6)
            ax.set_xlim(0, 1.28 * max(a))
            ax.set_xticks([])
            for j, x in enumerate(a):
                ax.text(x + 0.015 * a.max(), j, f"{x:.3f}", va="center", fontsize=10)
    fig.subplots_adjust(left=0.11, right=0.975, bottom=0.1, wspace=0.29)
    fig.savefig("results/visual.png", dpi=168)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["trajectory", "visual"])
    mode = parser.parse_args().mode
    if mode == "trajectory":
        trajectory()
    else:
        visual()
