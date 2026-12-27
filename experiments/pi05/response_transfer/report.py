"""Build reproducible figures and per-fold tables from the saved metrics."""

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from distill import SPECS, jsonread
from evaluate import TARGETS

PAIRS = [
    ("quest", "pen"),
    ("pen", "quest"),
    ("quest", "quest"),
    ("pen", "pen"),
    ("quest", "sim"),
    ("pen", "sim"),
]
LABEL = {"quest": "Quest", "pen": "Pen", "sim": "仿真"}
METRICS = ["language", "vision", "interaction", "core"]
NAMES = ["语言响应", "局部遮挡", "图文交互", "动作 MSE"]
METHODS = ["language", "vision", "lv", "joint", "strong"]
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK SC",
        "axes.unicode_minus": False,
        "font.size": 11,
        "text.color": "#132f43",
        "xtick.color": "#132f43",
        "ytick.color": "#132f43",
    }
)


def caption(s, t):
    return LABEL[s] + " → " + LABEL[t]


def heatmap(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.subplots_adjust(top=0.68, bottom=0.05, left=0.115, right=0.982, wspace=0.33)
    fig.text(
        0.04, 0.9, "整段留出实验  ·  初始三个种子的消融结果", fontsize=17, weight="bold"
    )
    fig.text(
        0.04,
        0.804,
        "与相同训练样本的逐点蒸馏相比，绿色为误差下降，橙色为误差上升。单位为百分比。",
        size=11,
    )
    cmap = LinearSegmentedColormap.from_list(
        "errors", ["#b84a16", "#fbf8f3", "#007570"]
    )
    for ax, (s, t) in zip(axes, PAIRS[:2], strict=True):
        z = np.array(
            [
                [data[t][s]["all"][key][m]["reduction_pct"] for key in METRICS]
                for m in METHODS
            ]
        )
        ax.imshow(z, cmap=cmap, vmin=-12, vmax=12, aspect="auto")
        ax.set_title(caption(s, t), color="#132f43", weight="bold", pad=13)
        ax.set_xticks(range(4), NAMES)
        ax.set_yticks(range(5), ["语言", "视觉", "语言 + 视觉", "联合", "联合 × 4"])
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (i, j), x in np.ndenumerate(z):
            ax.text(
                j,
                i,
                f"{x:+.2f}",
                ha="center",
                va="center",
                color="white" if abs(x) > 8 else "#183441",
            )
    fig.savefig("outputs/folds.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def write_tables(data):
    doc = [
        "# 逐组复核表",
        "每个标题按训练视频 → 测试视频排列。前四组的语言、视觉和交互使用 open / close、put 局部遮挡和两种变化的差中差。仿真使用 pick / put、pick 局部遮挡及其差中差。响应列为相对 L2 误差，动作列为六个条件的原始 MSE。越低越好。初始三组训练种子的指标等权平均，原生采样器只有一份预测。",
        "",
    ]
    for s, t in PAIRS:
        doc.extend(
            [
                "## " + caption(s, t),
                "",
                "| 方法 | 语言 | 视觉 | 交互 | 动作 MSE | 背景 | put / place | close / shut |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m in ["two", "five", *SPECS]:
            vals = [
                data[t][s]["all"][key][m]["value"]
                for key in METRICS + ["background", "place", "shut"]
            ]
            doc.append(
                "| "
                + m
                + " | "
                + " | ".join(
                    f"{v:.7f}" if i == 3 else f"{v:.4f}" for i, v in enumerate(vals)
                )
                + " |"
            )
        doc.append("")
    Path("tables.md").write_text("\n".join(doc))


if __name__ == "__main__":
    data = {t: jsonread(f"outputs/{t}-metrics.json") for t in TARGETS}
    heatmap(data)
    write_tables(data)
