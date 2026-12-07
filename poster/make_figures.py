#!/usr/bin/env python3
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

OUT = Path(__file__).resolve().parent

INK = "#111827"
NEUTRAL = "#7f7f7f"
LIGHT = "#dfdfdf"
NAVY = "#27324a"
GREEN = "#2ca02c"
GREEN_DK = "#1d681d"
GREEN_4 = "#afdbaf"
RED = "#d62728"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 26,
    "axes.labelsize": 26,
    "xtick.labelsize": 28,
    "ytick.labelsize": 28,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.8,
    "xtick.major.width": 1.8,
    "ytick.major.width": 1.8,
    "xtick.major.size": 7,
    "ytick.major.size": 7,
    "svg.fonttype": "path",
    "svg.hashsalt": "afd-final",
    "axes.edgecolor": NEUTRAL,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": NEUTRAL,
    "ytick.color": NEUTRAL,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def fig_ablation(size):
    fig, ax = plt.subplots(figsize=size)
    coloc = 4284
    rows = [
        ("First AFD in JAX", 3163, "−26%", LIGHT),
        ("+ Role branching", 3639, "−15%", LIGHT),
        ("+ Snake ring and 8-bit weights", 3893, "−9%", LIGHT),
        ("+ Decode ping-pong", 4225, "−1%", LIGHT),
        ("+ Pallas kernel", 4503, "+5%", GREEN_4),
        ("+ Prefill ping-pong", 5180, "+21%", GREEN),
    ]
    ys = list(range(len(rows) - 1, -1, -1))
    top = len(rows) - 0.4
    ax.plot([coloc, coloc], [-0.5, top], color=NEUTRAL, ls="--", lw=2.6, zorder=2)
    ax.text(coloc + 120, top + 0.05, "Colocated 4,284", ha="right", va="bottom",
            fontsize=28, fontweight="bold", color=NEUTRAL)
    ax.text(8700, top + 0.05, "vs. colocated", ha="right", va="bottom", fontsize=26, color=NEUTRAL)
    for y, (label, val, delta, color) in zip(ys, rows):
        ax.barh(y, val, height=0.62, color=color, edgecolor="none", zorder=3)
        ax.text(-150, y, label, ha="right", va="center", fontsize=30, color=INK)
        ax.text(140, y, f"{val:,}", ha="left", va="center", fontsize=30, fontweight="bold", zorder=4,
                color="#ffffff" if color == GREEN else INK)
        ax.text(8700, y, delta, ha="right", va="center", fontsize=30, fontweight="bold",
                color=GREEN_DK if delta.startswith("+") else RED)
    ax.set_xlim(-7000, 8800)
    ax.set_ylim(-0.5, len(rows) - 0.05)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.02)
    save(fig, "fig_ablation")


def fig_pareto(size):
    users = [16, 64, 128, 256, 384, 512]
    fig, axes = plt.subplots(3, 1, figsize=size, sharex=True)
    panels = [
        ("Default: 1K in / 256 out", [1405, 3586, 5180, 6519, 6723, 7420],
         [1279, 3196, 4284, 4607, 4796, 5085], [0, 2000, 4000, 6000, 8000], "+46%"),
        ("Long prompt: 4K in / 256 out", [998, 1790, 1989, 1955, 1975, 2023],
         [770, 1235, 1375, 1414, 1431, 1426], [0, 500, 1000, 1500, 2000], "+42%"),
        ("Long output: 256 in / 1K out", [1703, 4922, 8336, 12946, 14696, 18886],
         [1741, 6045, 10510, 11754, 13408, 15905], [0, 5000, 10000, 15000, 20000], "+19%"),
    ]
    for idx, (ax, (title, afd, col, yticks, gain)) in enumerate(zip(axes, panels)):
        ax.hlines(yticks[1:], 0, 512, color="#e2e8f0", lw=1.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.fill_between(users, col, afd, where=[a >= c for a, c in zip(afd, col)], interpolate=True,
                        color=GREEN, alpha=0.13, lw=0, zorder=1)
        ax.fill_between(users, col, afd, where=[a < c for a, c in zip(afd, col)], interpolate=True,
                        color=RED, alpha=0.12, lw=0, zorder=1)
        ax.plot(users, col, ls="--", color=NEUTRAL, lw=4.0, marker="s", ms=11, zorder=3, label="Colocated")
        ax.plot(users, afd, ls="-", color=GREEN, lw=5.6, marker="o", ms=13, zorder=4, label="AFD (ours)")
        ax.annotate(gain, (users[-1], afd[-1]), xytext=(0, 30), textcoords="offset points",
                    fontsize=34, fontweight="bold", color=GREEN_DK, ha="center", va="bottom")
        ax.annotate("AFD (ours)", (users[-1], afd[-1]), xytext=(18, 0), textcoords="offset points",
                    fontsize=28, fontweight="bold", color=GREEN_DK, ha="left", va="center")
        ax.annotate("Colocated", (users[-1], col[-1]), xytext=(18, 0), textcoords="offset points",
                    fontsize=28, color=NEUTRAL, ha="left", va="center")
        ax.text(0.0, 0.97, title, transform=blended_transform_factory(fig.transFigure, ax.transAxes),
                fontsize=32, fontweight="bold", color=NAVY, ha="left", va="top")
        ax.set_xlim(0, 640)
        ax.spines["bottom"].set_bounds(0, 512)
        ax.set_ylim(0, yticks[-1] * 1.24)
        ax.set_xticks([16, 64, 128, 256, 384, 512])
        ax.set_yticks(yticks, [f"{v:,}" for v in yticks])
        if idx == 1:
            ax.set_ylabel("Output tokens/s", fontsize=28, labelpad=14)
        if idx == len(panels) - 1:
            ax.set_xlabel("Concurrent users", fontsize=28, labelpad=12)
            ax.xaxis.label.set_x(256 / 640)
        else:
            ax.tick_params(axis="x", labelbottom=False)
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_pareto")


if __name__ == "__main__":
    sizes = json.loads((OUT / "fig_sizes.json").read_text())
    fig_ablation(sizes["fig_ablation"])
    fig_pareto(sizes["fig_pareto"])
