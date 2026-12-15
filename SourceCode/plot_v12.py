"""Build a compact V12 research figure from the checked result tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import dispersion_v12 as dm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager


def plot():
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, slate, teal, clay, light = "#102e41", "#486174", "#08786b", "#b94a31", "#dce8ea"
    data = pd.read_csv(dm.OUT / "gain_attribution.csv").set_index("period")
    d = data.loc[["100", "150", "200", "validation"]]
    details = pd.read_csv(dm.OUT / "expert_changes.csv")
    t = details[details.period.isin(["100", "150", "200"])].sort_values("date_enc")
    auc = pd.read_csv(dm.OUT / "reported.csv").iloc[0]
    fig = plt.figure(figsize=(13.4, 7.2), dpi=140)
    fig.text(0.043, 0.925, "V12    /    用市场信号调整个股排序", fontsize=19, weight="bold", color=ink)
    fig.text(
        0.043, 0.860, "保留每日原始均分与标准差，按预测行情混合两组个股模型。", fontsize=11.3, color=slate
    )
    fig.text(
        0.955,
        0.92,
        f"公榜    {auc.previous_best:.5f}   →   {auc.public_score:.5f}",
        ha="right",
        color=teal,
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.955,
        0.86,
        f"实测增量   {auc.gain:+.5f}      ·      第 {int(auc.team_entries)} 次提交",
        ha="right",
        fontsize=11,
        color=slate,
    )
    ax = fig.add_axes([0.064, 0.518, 0.39, 0.225])
    ax2 = fig.add_axes([0.558, 0.518, 0.385, 0.225])
    for a, field, label, limit in [
        (ax, "pooled_delta", "整体 AUC 增量", 0.00192),
        (ax2, "daily_delta", "日均 AUC 增量", 0.0235),
    ]:
        a.set_title(label, loc="left", fontsize=12.5, color=ink, weight="bold", pad=13)
        height = d[field].to_numpy()
        a.bar(np.arange(4), height, width=0.61, color=[teal] * 3 + ["#416d9c"])
        for i, h in enumerate(height):
            a.text(i, h + limit * 0.045, f"{h:+.5f}", ha="center", fontsize=10, color=ink)
        a.set_xticks(np.arange(4), ["100–149", "150–199", "200–249", "官方验证"])
        a.set_yticks([])
        a.set_ylim(0, limit)
        a.spines[:].set_visible(False)
        a.axhline(0, color=light, lw=2)
        a.tick_params(length=0, labelcolor=slate, pad=6)
    b = fig.add_axes([0.079, 0.153, 0.857, 0.205])
    b.set_title(
        f"逐日个股排序的得失    /    {int((t.gain > 0).sum())} 天提高，{int((t.gain < 0).sum())} 天下降",
        loc="left",
        fontsize=12.5,
        color=ink,
        weight="bold",
        pad=9,
    )
    b.bar(t.date_enc, t.gain, width=0.86, color=np.where(t.gain > 0, teal, clay))
    b.axhline(0, color=slate, lw=0.8)
    for v in (149.5, 199.5):
        b.axvline(v, color=light, ls="--")
    b.set_xlim(99, 250)
    b.set_xticks([100, 125, 150, 175, 200, 225, 249])
    b.set_yticks([-0.15, -0.10, -0.05, 0, 0.05])
    b.spines[:].set_visible(False)
    b.tick_params(length=0, labelcolor=slate, pad=6, labelsize=9)
    b.grid(axis="y", color=light, lw=0.6)
    b.set_axisbelow(True)
    fig.text(
        0.043,
        0.047,
        "相对 V8-B。下图横轴为 Train 日期编码。三个滚动段分别训练，官方验证另列。公榜约占测试数据的 30%。",
        fontsize=10,
        color=slate,
    )
    fig.savefig(dm.OUT / "v12_review.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
