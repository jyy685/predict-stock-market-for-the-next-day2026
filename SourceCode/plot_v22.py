"""V22. Visual summary from the frozen tables, without loading raw panels."""
import os
from pathlib import Path
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["MPLCONFIGDIR"] = str(Path("outputs/v22/mpl").resolve())
Path(os.environ["MPLCONFIGDIR"]).mkdir(exist_ok=True,parents=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

OUT = Path("Results/V22")
TEAL = "#087773"
ORANGE = "#bd5329"
INK = "#183449"
TEXT = "#506879"
GRID = "#d7e3e8"


def create():
    font = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts/msyh.ttc"
    family = FontProperties(fname=font).get_name() if font.exists() else "Noto Sans CJK SC"
    plt.rcParams.update({"font.family":family,"axes.unicode_minus":False, "text.color":INK,
                         "xtick.color":TEXT,"ytick.color":TEXT,"axes.labelcolor":TEXT,"font.size":11})
    frame = pd.concat([pd.read_csv(OUT/f"{name}_groups.csv") for name in ("train","holdout")])
    frame = frame[frame.group=="agreement"].set_index(["period","level"])
    selected = ["100","150","200","rolling","offset","frozen","validation"]
    labels = ["100–149","150–199","200–249","滚动合并","平移合并","冻结窗口","官方验证"]
    fig = plt.figure(figsize=(14,7.2),facecolor="white")
    fig.text(.051,.93,"量价同向时，次日更常延续吗？",fontsize=21,weight="bold")
    fig.text(.051,.86,"滚动 150 天里，同向组 57/96 天延续，异向组 24/54 天延续。到了官方验证，两组的延续率都超过了 50%。",fontsize=12,color=TEXT)
    left = fig.add_axes([.125,.225,.36,.47])
    fig.text(.051,.773,"实际延续率",fontsize=14,weight="bold")
    fig.text(.225,.773,"●  同向组",fontsize=11,color=TEAL)
    fig.text(.328,.773,"●  异向组",fontsize=11,color=ORANGE)
    left.axvline(.5,color="#8ca4b1",ls="--",lw=1.2)
    for i,key in enumerate(selected):
        a,b = [frame.loc[(key,j)] for j in (1,0)]
        left.hlines(i,min(a.hit,b.hit),max(a.hit,b.hit),color="#acc4cf",lw=2.5,zorder=1)
        for j,g,col in [(1,a,TEAL),(0,b,ORANGE)]:
            is_right = (j==1)==(a.hit>b.hit)
            left.scatter(g.hit,i,s=69,color=col,zorder=3,edgecolor="white",lw=1.)
            left.annotate(f"{100*g.hit:.1f}%  ({int(g.n)})",(g.hit,i),textcoords="offset points",
                          xytext=(8 if is_right else -8,-3),ha="left" if is_right else "right",
                          color=col,fontsize=9.5)
    left.set(ylim=(6.55,-.6),xlim=(.18,1.09),yticks=np.arange(7),yticklabels=labels,
             xticks=[.2,.4,.6,.8,1.])
    left.xaxis.set_major_formatter(PercentFormatter(1.,0))
    left.tick_params(length=0,pad=9)
    left.grid(axis="x",color=GRID)
    left.set_axisbelow(True)
    left.spines[:].set_visible(False)
    left.axhline(2.5,color="#b8cbd4",ls=":",lw=1.)
    fig.text(.555,.773,"根据同异向修正 V21 后的 AUC 增量",fontsize=14,weight="bold")
    array = pd.read_csv(OUT/"folds.csv")
    a = array[array.model=="V21+agreement"].set_index("period")
    r = a.loc[["100","150","200"]]
    o = a.loc[["offset_75","offset_125","offset_175"]]
    series = [r.delta_pooled.mean(),o.delta_pooled.mean(),r.delta_long12.mean(),
              r.delta_sparse12.mean(),o.delta_sparse12.mean(),r.four.mean(),a.loc["validation","delta_pooled"]]
    names = ["滚动整体","平移整体","滚动长间隔","滚动固定 12 日","平移固定 12 日","滚动四日组合","官方验证整体"]
    right = fig.add_axes([.66,.225,.304,.47])
    bars = right.barh(np.arange(7),series,height=.52,color=[TEAL if x>=0 else ORANGE for x in series])
    for bar,x in zip(bars,series):
        right.annotate(f"{x:+.5f}",(x,bar.get_y()+bar.get_height()/2),
                       textcoords="offset points",xytext=(4 if x>=0 else -4,-3),
                       ha="left" if x>=0 else "right",fontsize=9.5,color=TEAL if x>=0 else ORANGE)
    right.set(xlim=(-.0087,.0082),yticks=np.arange(7),yticklabels=names,ylim=(6.55,-.6),xticks=[-.005,0,.005])
    right.spines[:].set_visible(False)
    right.set_axisbelow(True)
    right.axvline(0,color="#8ca4b1",lw=1)
    right.tick_params(length=0,pad=9)
    right.grid(axis="x",color=GRID)
    fig.text(.051,.102,"左图括号内为日期数。同向指日内修复与匹配换手两个分位同时高于或同时低于各自历史中点。右图同向时预测延续，异向时预测反转。",fontsize=10.5,color=TEXT)
    fig.text(.051,.055,"平移合并仅含 Train 内的三个窗口。右图长间隔含全部相距至少 12 日的跨日股票对。各组回测有重叠，修正规则在看到训练分组后提出。",fontsize=10.5,color=TEXT)
    fig.savefig(OUT/"agreement.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    create()
