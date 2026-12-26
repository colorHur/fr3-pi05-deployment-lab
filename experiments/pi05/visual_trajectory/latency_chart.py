"""Build a GitHub-friendly SVG from recorded dynamic-input sampling times."""

from audit_results import ROOT, load, percentile


def render():
    times = load("replay")["timings"]
    models = load("summary")["all"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="328" viewBox="0 0 1000 328" role="img" aria-labelledby="title desc">',
        '<title id="title">π0.5 动作采样 P95 与教师拟合误差</title>',
        '<desc id="desc">相同的图像前缀缓存下，CUDA Graph 十步、五步和蒸馏两步的 P95 分别为 67.82、34.60 和 13.94 毫秒。</desc>',
        '<rect width="1000" height="328" rx="14" fill="#f6f8fa"/>',
        '<g font-family="system-ui, sans-serif" fill="#172f47">',
    ]

    def label(x, y, value, size=15, weight=400, color="#253f56", align="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{value}</text>'
        )

    label(28, 36, "动作采样 P95（ms）", 21, 700)
    for x, color, title in [
        (485, "#93a7b9", "普通执行"),
        (640, "#087e79", "CUDA Graph"),
    ]:
        out.append(
            f'<rect x="{x}" y="23" width="20" height="11" rx="3" fill="{color}"/>'
        )
        label(x + 29, 35, title)
    label(891, 35, "教师 MSE", 16, 600, align="middle")
    base, scale = 162, 4.87
    for i, (key, title) in enumerate(
        [("teacher", "十步教师"), ("five", "原生五步"), ("pair", "蒸馏两步")]
    ):
        y = 89 + i * 73
        label(28, y + 6, title, 17, 600)
        for j, (mode, color) in enumerate([("eager", "#93a7b9"), ("graph", "#087e79")]):
            v = percentile(times[f"{key}_{mode}"]["raw_ms"], 0.95)
            h = y - 20 + j * 24
            out.append(
                f'<rect x="{base}" y="{h}" width="{scale * v:.3f}" height="15" rx="3" fill="{color}"/>'
            )
            label(
                round(
                    max(base + scale * v + 9, base + 1000 / 24 * scale + 9)
                    if key == "five" and mode == "graph"
                    else base + scale * v + 9
                ),
                h + 13,
                f"{v:.2f}",
                15,
                600,
            )
        label(
            891,
            y + 6,
            "参考" if key == "teacher" else f"{models[key]['mse']:.6f}",
            17,
            600,
            align="middle",
        )
    mark = base + 1000 / 24 * scale
    out.append(
        f'<path d="M{mark:.2f} 56V267" stroke="#ad5926" stroke-width="2" stroke-dasharray="4 4"/>'
    )
    label(round(mark) + 8, 284, "24 Hz 单周期 41.67 ms", 14, 600, "#9d461b")
    label(
        28,
        311,
        "固定批量 1  ·  8 组输入轮换  ·  每种模式 36 次  ·  计时从图像 KV 就绪开始，不含视觉编码与通信",
        15,
        400,
        "#536b7d",
    )
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "latency.svg").write_text(render(), encoding="utf-8")
