"""Draw V17 bin counts and paired shifts from the historical score tables."""
import os
from pathlib import Path
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["MPLCONFIGDIR"] = str(Path("outputs/v17/mpl").resolve())
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True,exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np

from features_v17 import RESULT, ROLL


def create():
    font = Path(os.environ.get("WINDIR","C:/Windows")) / "Fonts/msyh.ttc"
    family = FontProperties(fname=font).get_name() if font.exists() else "Noto Sans CJK SC"
    plt.rcParams.update({"font.family":family,"axes.unicode_minus":False, "text.color":"#163347",
                         "axes.edgecolor":"#bccbd4","xtick.color":"#526e7d","ytick.color":"#526e7d",
                         "axes.labelcolor":"#526e7d","font.size":10})
    bins = pd.read_csv(RESULT/"bins.csv")
    df = pd.concat([pd.read_csv(RESULT/"support_folds.csv"),pd.read_csv(RESULT/"offset_folds.csv")])
    card = df[df.model=="V12+today_k10_hard"].set_index("period")
    fig = plt.figure(figsize=(13.5,7.6),facecolor="white")
    fig.text(.064,.944,"相似日的走势能不能外推？",fontsize=19,weight="bold")
    fig.text(.064,.899,"上图按各训练段的上涨比例五分位分箱。横轴取箱内今日上涨比例均值，点旁数字是该箱的实际日期数。",fontsize=11)
    grid = fig.add_gridspec(2,4,left=.074,right=.976,bottom=.128,top=.816,hspace=.85,wspace=.22,height_ratios=[1,1.02])
    for i,(key,label) in enumerate(zip([*ROLL,"validation"],["100–149 日","150–199 日","200–249 日","官方验证 250–274 日"])):
        ax = fig.add_subplot(grid[0,i])
        g = bins[bins.period==key]
        color = "#087b79" if i<3 else "#bc5921"
        ax.axhline(0,color="#9cabb6",linewidth=.9)
        ax.plot(g.today,100*g.delta,color=color,marker="o",lw=1.8,ms=5)
        for x,y,c in zip(g.today,g.delta,g["count"]):
            ax.annotate(str(c),(x,100*y),xytext=(0,7),textcoords="offset points",
                        ha="center",fontsize=9,color=color,weight="bold")
        ax.set(xlim=(0,1),ylim=(-45,55),xticks=[0,.25,.5,.75,1],yticks=[-40,-20,0,20,40])
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        if i==0:
            ax.set_ylabel("次日减今日（百分点）")
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.set_title(label,loc="left",fontsize=11,color=color,pad=9,weight="bold")
        ax.grid(axis="y",color="#e2eaef",zorder=-3)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    ax = fig.add_subplot(grid[1,:])
    keys = [*ROLL,"offset_75","offset_125","offset_175","frozen","validation"]
    labels = ["100–149","150–199","200–249","75–124","125–174","175–224","冻结 150–249","验证 250–274"]
    ax.set_title("超出历史范围时停用 10 近邻，图中显示相对 V12 的 AUC 增量",loc="left",weight="bold",pad=14,fontsize=12)
    xx = np.arange(len(keys))
    ax.axhline(0,color="#8299a8",lw=.85)
    for j, (metric, title, color) in enumerate((("delta_pooled","整体 AUC","#087b79"),
                                                ("delta_sparse12","固定间隔 12 日","#c96c37"))):
        bars = ax.bar(xx+(j-.5)*.34,card.loc[keys,metric],width=.31,label=title,color=color)
        ax.bar_label(bars,labels=[f"{v:+.5f}" for v in card.loc[keys,metric]],padding=3,fontsize=8,color=color)
    for loc in [2.5,5.5,6.5]:
        ax.axvline(loc,color="#d1dee6",lw=1,ls="--")
    ax.set_xticks(xx,labels)
    ax.set_ylim(-.0078,.0107)
    ax.set_xlim(-.5,7.5)
    ax.set_yticks([-.005,0,.005,.010])
    ax.tick_params(length=0,pad=6,labelsize=9)
    ax.grid(axis="y",color="#e2eaef")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper right",bbox_to_anchor=(1,1.26),ncol=2,frameon=False,fontsize=10)
    fig.text(.074,.041,"前三组为原滚动窗，随后三组为平移窗。样本互有重叠。停用规则在查看本轮验证后追加，验证仅供复核。",fontsize=10,color="#536d7b")
    fig.savefig(RESULT/"breadth_and_offsets.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    create()
