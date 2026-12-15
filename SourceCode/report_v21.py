"""Reconcile historical, pre-submission and reported V21 outcomes and draw the project review."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import dispersion_v12 as dm
import export_v21 as release
import market_export as export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tilt_v21 as tilt
from matplotlib import font_manager
from threadpoolctl import threadpool_limits

OUT = tilt.OUT


def record():
    payload = json.loads(release.MANIFEST.read_text(encoding="utf-8"))
    observed = pd.read_csv(OUT / "reported.csv").iloc[0]
    plan = pd.read_csv(release.PREDICTION).iloc[0]
    assert observed.status == "Complete" and observed.file == plan.file == release.DEST.name
    assert observed.sha256 == plan.sha256 == payload["submission"]["sha256"] == export.sha256(release.DEST)
    assert abs(observed.gain - (observed.public_score - plan.public_reference)) < 1e-10
    old = pd.read_csv("Results/V12/reported.csv").iloc[0]
    assert old.public_score == plan.public_reference == observed.previous_best
    assert payload["decision"] == export.sha256(OUT / "decision.md")
    s = pd.read_csv(OUT / "summary.csv")
    selection = s[(s.model == "V21") & (s.reference == "V12")].iloc[0]
    assert abs(selection.pooled - plan.rolling_delta) < 1e-9
    costs = pd.read_csv(OUT / "attribution.csv")
    costs["delta"] = costs.auc - costs.V12
    costs["agrees"] = (costs.market > 0) == (costs.rate > 0.5)
    rows = []
    for key, mask in [
        ("rolling", costs.period.isin(["100", "150", "200"])),
        ("validation", costs.period == "validation"),
    ]:
        sub = costs[mask]
        for group, df in [
            ("all", sub),
            ("same_direction", sub[sub.agrees]),
            ("wrong_direction", sub[~sub.agrees]),
        ]:
            rows.append(
                dict(
                    period=key,
                    group=group,
                    n=len(df),
                    wins=(df.delta > 0).sum(),
                    mean=df.delta.mean(),
                    median=df.delta.median(),
                    worst=df.delta.min(),
                    best=df.delta.max(),
                    worst_date=df.loc[df.delta.idxmin(), "date_enc"],
                )
            )
    dm.save_csv(pd.DataFrame(rows), "direction_risk.csv", OUT)
    sources = [
        ("V12", "V14", "V12"),
        ("V14", "V14", "nongraph"),
        ("V19", "V19", "both"),
        ("V21", "V21", "V21"),
    ]
    table = []
    for name, folder, tag in sources:
        f = pd.read_csv(f"Results/{folder}/folds.csv")
        if "reference" in f:
            f = f[f.reference == "V12"]
        f = f[f.model == tag]
        average = f[f.period.isin(["100", "150", "200"])][["auc", "daily_auc", "fixed12"]].mean()
        val = f[f.period == "validation"].iloc[0]
        table.append(
            dict(
                version=name,
                pooled=average.auc,
                sparse12=average.fixed12,
                daily=average.daily_auc,
                validation=val.auc,
                validation_daily=val.daily_auc,
                public={"V12": old.public_score, "V21": observed.public_score}.get(name, np.nan),
            )
        )
    metrics = pd.DataFrame(table)
    dm.save_csv(metrics, "lineage.csv", OUT)
    for field, datum in [
        ("pooled", plan.rolling_delta),
        ("daily", selection.daily),
        ("sparse12", plan.sparse12_delta),
        ("validation", plan.validation_delta),
    ]:
        np.testing.assert_allclose(
            metrics.iloc[-1][field] - metrics.iloc[0][field], datum, atol=3e-10, rtol=0
        )
    report = dict(
        reference=old.public_score,
        score=observed.public_score,
        shadow=plan.shadow_forecast,
        delta=observed.gain,
        abs_error=abs(plan.shadow_forecast - observed.public_score),
        rank=int(observed["rank"]),
        remaining=int(observed.remaining),
        status=observed.status,
        public_source="Kaggle Submissions and Leaderboard",
        selection_changed=False,
    )
    (OUT / "reconciliation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    return metrics, costs, report


def plot(metrics, costs, report):
    for path in ["C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False
    ink = "#122d40"
    slate = "#4d6575"
    teal = "#007b70"
    red = "#b94c34"
    thin = "#d3dfe3"
    fig = plt.figure(figsize=(13.6, 7.25), dpi=144, facecolor="white")
    fig.text(
        0.05, 0.922, "V21    /    价格信息和共动网络能改善多少排序？", fontsize=19, color=ink, weight="bold"
    )
    fig.text(
        0.05,
        0.86,
        "保留 V12 的每日原始均分和标准差。三折共 150 日，另用 25 日官方验证。",
        fontsize=11,
        color=slate,
    )
    fig.text(
        0.95,
        0.921,
        f"公榜   {report['reference']:.5f}   →   {report['score']:.5f}",
        ha="right",
        color=teal,
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.95,
        0.861,
        f"事前估计   {report['shadow']:.5f}      实际增量   +{report['delta']:.5f}",
        ha="right",
        color=slate,
        fontsize=10.6,
    )
    ax = fig.add_axes([0.065, 0.44, 0.885, 0.30])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.text(0.05, 0.776, "各阶段的 AUC", fontsize=13, weight="bold", color=ink)
    labels = ["模型", "滚动整体", "固定间隔 12 日", "滚动日均", "官方整体", "官方日均", "公榜"]
    pos = [0.0, 0.309, 0.463, 0.604, 0.739, 0.862, 0.99]
    for i, (x, key) in enumerate(zip(pos, labels, strict=True)):
        ax.text(x, 0.911, key, ha="right" if i else "left", va="center", color=slate, fontsize=10.5)
    names = ["V12   原条件排序", "V14   加价格形态与跳空", "V19   加成交与价格格数", "V21   加共动网络"]
    for i, (_, row) in enumerate(metrics.iterrows()):
        y = 0.72 - i * 0.198
        ax.axhline(y + 0.098, color=thin, lw=0.75)
        ax.text(0, y, names[i], ha="left", va="center", fontsize=11, color=teal if i == 3 else ink)
        for j, key in enumerate(
            ["pooled", "sparse12", "daily", "validation", "validation_daily", "public"]
        ):
            value = row[key]
            ax.text(
                pos[j + 1],
                y,
                ("未单独提交" if pd.isna(value) else f"{value:.5f}"),
                ha="right",
                va="center",
                fontsize=10.9 if pd.notna(value) else 9.7,
                color=slate if pd.isna(value) else (teal if i == 3 else ink),
                weight="bold" if i == 3 else "normal",
            )
    ax.axhline(0.026, color=thin, lw=0.8)
    d = costs[costs.period.isin(["100", "150", "200"])]
    fig.text(0.05, 0.372, "每个滚动日，V21 相对 V12 的日内 AUC 变化", fontsize=13, weight="bold", color=ink)
    fig.text(
        0.95,
        0.372,
        f"{int((d.delta > 0).sum())} 日提高     均值 {d.delta.mean():+.5f}     最差 {d.delta.min():+.5f}",
        ha="right",
        color=slate,
        fontsize=10.5,
    )
    ax = fig.add_axes([0.093, 0.132, 0.851, 0.197])
    for v in [149.5, 199.5]:
        ax.axvline(v, color=thin, lw=0.8, ls="--")
    ax.bar(d.date_enc, d.delta, color=np.where(d.delta > 0, teal, red), width=0.8)
    ax.axhline(0, color=ink, lw=0.8)
    ax.set(xlim=(99, 250), xticks=[100, 125, 150, 175, 200, 225, 249], yticks=[-0.08, -0.04, 0, 0.04, 0.08])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, labelcolor=slate, pad=4, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=thin, lw=0.55, alpha=0.6)
    fig.text(
        0.05,
        0.044,
        "横轴为匿名交易日编号。官方验证曾多次用于对照，不能当作独立盲测。公榜只覆盖约 30% 的测试数据。",
        fontsize=9.8,
        color=slate,
    )
    fig.savefig(OUT / "v21_review.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        result = record()
        plot(*result)
        print(result[0].round(6).to_string(index=False))
