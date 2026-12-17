"""Two diagnostics for model similarity, using only public reports and historical aggregates."""

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

mpl.use("Agg")
OUT = Path("Results/V36")
INK = "#142D40"
TEAL = "#007A72"
DIM = "#485F72"
LIGHT = "#E1E8EA"
ORANGE = "#AF4818"
FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
BOLD = FONT.with_name("msyhbd.ttc")
REN = {"V5 stable": "V5 稳健", "V5 aggressive": "V5 激进", "size_safe": "V10"}


def txt(fig, x, y, title, n=11, color=INK, bold=False):
    path = BOLD if bold else FONT
    fp = (
        FontProperties(fname=path, size=n)
        if path.exists()
        else FontProperties(family="Noto Sans CJK SC", size=n, weight="bold" if bold else "normal")
    )
    return fig.text(x, y, title, fontproperties=fp, color=color, va="center")


def rule(fig, y, x1=0.051, x2=0.95, color=LIGHT):
    fig.add_artist(Line2D([x1, x2], [y, y], lw=1, color=color, transform=fig.transFigure))


def rect(fig, x, y, w, h, c):
    fig.add_artist(Rectangle((x, y), w, h, linewidth=0, color=c, transform=fig.transFigure, zorder=-1))


def main():
    pairs = pd.read_csv(OUT / "pairs.csv")
    nearest = pd.read_csv(OUT / "nearest.csv").sort_values("public", ascending=False)
    assoc = pd.read_csv(OUT / "associations.csv").set_index("quantity")
    if (
        len(pairs) != 55
        or len(nearest) != 11
        or nearest.matched.sum() != 2
        or not np.isfinite(pairs[["public_gap", "pair_rms"]]).all().all()
    ):
        raise ValueError("Data coverage changed")
    font = FontProperties(fname=FONT).get_name() if FONT.exists() else "Noto Sans CJK SC"
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "text.color": INK})
    fig = plt.figure(figsize=(13.35, 7.7), dpi=148, facecolor="white")
    txt(fig, 0.051, 0.95, "V36    /    次日涨跌预测     ·     模型差异检验", 10, TEAL, True)
    txt(fig, 0.051, 0.883, "公榜分数接近，历史表现有多像？", 21, INK, True)
    txt(
        fig,
        0.051,
        0.82,
        "本组 11 个已评分版本，两两比较 55 次。用相同的 150 个历史预测日，比较股票涨跌排序在各对日期上的表现。",
        11,
        DIM,
    )
    rule(fig, 0.783)
    txt(fig, 0.051, 0.74, "公榜分差越大，历史排序差异往往也越大", 12.5, INK, True)
    txt(
        fig,
        0.051,
        0.696,
        f"全部日期对的秩相关为 {assoc.loc['pair_rms', 'spearman']:.2f}，只看同日比较时为 {assoc.loc['daily_rms', 'spearman']:.2f}。",
        10.5,
        DIM,
    )
    ax = fig.add_axes([0.104, 0.272, 0.364, 0.335])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.set(xlim=(-0.0008, 0.033), ylim=(-0.013, 0.477))
    ax.set_xticks([0, 0.01, 0.02, 0.03], ["0", "0.01", "0.02", "0.03"])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("公榜 ROC-AUC 绝对分差", fontsize=10.2, labelpad=8, color=DIM)
    ax.tick_params(axis="both", labelsize=9.5, labelcolor=DIM, pad=4, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#91A6B3")
    txt(fig, 0.052, 0.641, "历史日期对胜率差的均方根", 9.5, DIM)
    ax.scatter(
        pairs.public_gap,
        pairs.pair_rms,
        color="#6C8CAB",
        s=32,
        edgecolor="white",
        linewidth=0.65,
        alpha=0.84,
        clip_on=False,
    )
    for a, b, label, dx, dy, c in [
        ("V7-A", "V8-A", "V7-A 与 V8-A", 20, -5, ORANGE),
        ("V3", "size_safe", "V3 与 V10", 16, 17, ORANGE),
        ("V12", "V21", "V12 与 V21", 24, 20, TEAL),
    ]:
        v = pairs[(pairs.a == a) & (pairs.b == b)].iloc[0]
        pt = (v.public_gap, v.pair_rms)
        ax.scatter(*pt, s=55, color=c, edgecolor="white", linewidth=0.7, zorder=4)
        ax.annotate(
            label,
            pt,
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.5,
            color=c,
            ha="left",
            va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.93, pad=1.0),
            arrowprops=dict(arrowstyle="-", color=c, lw=0.8),
            zorder=5,
        )
    txt(fig, 0.52, 0.74, "11 次寻找最相近版本，只有 2 次吻合", 12.5, INK, True)
    txt(fig, 0.52, 0.696, "V12 与 V21 互相匹配。其余 9 次指向不同的版本。", 10.5, DIM)
    for x, l in zip(
        [0.524, 0.617, 0.716, 0.842], ["版本", "公榜分", "分数最接近", "历史最接近"], strict=True
    ):
        txt(fig, x, 0.638, l, 9.6, DIM, True)
    rule(fig, 0.614, 0.519, 0.95)
    for i, r in enumerate(nearest.itertuples()):
        y = 0.596 - 0.035 * i
        if r.matched:
            rect(fig, 0.519, y - 0.0172, 0.431, 0.0344, "#E5F5F1")
        vals = [r.model, f"{r.public:.5f}", r.closest_score, r.nearest_pattern]
        for j, (x, t) in enumerate(zip([0.524, 0.617, 0.716, 0.842], vals, strict=True)):
            txt(
                fig,
                x,
                y,
                REN.get(t, t),
                9.9,
                TEAL if r.matched else (DIM if j == 1 else INK),
                r.matched and j != 1,
            )
        rule(fig, y - 0.0175, 0.519, 0.95, "#E9EFF1")
    rect(fig, 0.05, 0.066, 0.9, 0.087, "#F1F5F7")
    txt(fig, 0.064, 0.126, "怎样读这张图", 10.3, INK, True)
    txt(
        fig,
        0.17,
        0.126,
        "每个点代表两个版本。越靠左，公榜越接近。越靠下，不同日期间正负样本的排序表现越接近。",
        10,
        INK,
    )
    txt(
        fig,
        0.064,
        0.092,
        "V8-B 与 V10 日内排序相同，公榜仍相差 0.01233。总分可以提示差异，无法单独识别其他队伍的方法。",
        10,
        DIM,
    )
    txt(
        fig,
        0.051,
        0.032,
        "来源  ·  本组提交记录与历史折外预测     /     100–149、150–199、200–249 三段等权     /     每段按正负样本对数量加权",
        8.7,
        DIM,
    )
    fig.savefig(OUT / "similarity.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
