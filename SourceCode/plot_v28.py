"""只读取 V28 训练期汇总表。"""
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["MPLCONFIGDIR"] = str(Path("outputs/v28/mpl").resolve())
Path(os.environ["MPLCONFIGDIR"]).mkdir(exist_ok=True,parents=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

OUT = Path("Results/V28")
TEAL,ORANGE,INK,TEXT,GRID = "#13766e","#b34d23","#183449","#506879","#d7e3e8"


def draw():
    path = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts/msyh.ttc"
    family = FontProperties(fname=path).get_name() if path.exists() else "Noto Sans CJK SC"
    plt.rcParams.update({"font.family":family,"axes.unicode_minus":False,"text.color":INK,
                         "xtick.color":TEXT,"ytick.color":TEXT,"axes.labelcolor":TEXT,"font.size":11})
    fig = plt.figure(figsize=(14,7.25),facecolor="white")
    fig.text(.045,.928,"10% 附近常收在极值，次日市场排序仍不稳定",fontsize=21,weight="bold")
    fig.text(.045,.852,"按相近市场状态扣除历史留存率后，三折整体 AUC 增量为 +0.00029。仅看相隔至少 12 日的股票对，增量降至 -0.00098。",fontsize=12,color=TEXT)
    fig.text(.045,.761,"触及后收在极值的比例",fontsize=14,weight="bold")
    fig.text(.282,.761,"●  上侧",fontsize=11,color=TEAL)
    fig.text(.374,.761,"●  下侧",fontsize=11,color=ORANGE)
    left = fig.add_axes([.09,.235,.365,.443])
    counts = pd.read_csv(OUT/"coverage.csv").set_index(["level","side"])
    for i,val in enumerate((.05,.08,.10,.20)):
        if val==.20:
            left.text(.025,i,"没有触及事件",color=TEXT,va="center",fontsize=10.5)
            continue
        for side,offset,col in (("u",-.17,TEAL),("d",.17,ORANGE)):
            g = counts.loc[(val,side)]
            y = i+offset
            left.barh(y,g.fraction,height=.225,color=col)
            left.text(g.fraction+.015,y,f"{g.fraction:.1%}   ({int(g.n):,})",va="center",color=col,fontsize=10)
    left.set(xlim=(0.,.96),xticks=np.arange(0.,.81,.20),yticks=np.arange(4),
             yticklabels=["5%","8%","10%","20%"],ylim=(3.49,-.53))
    left.xaxis.set_major_formatter(PercentFormatter(1.,0))
    fig.text(.52,.761,"平移 V21 后的 AUC 增量",fontsize=14,weight="bold")
    fig.text(.718,.761,"●  相隔 1–11 日",fontsize=11,color=TEAL)
    fig.text(.843,.761,"●  至少 12 日",fontsize=11,color=ORANGE)
    right = fig.add_axes([.61,.235,.345,.443])
    data = pd.read_csv(OUT/"partitions.csv").set_index(["period","partition"])
    for i,key in enumerate(["100","150","200","rolling"]):
        for kind,offset,col in (("near",-.17,TEAL),("long",.17,ORANGE)):
            delta = data.loc[(key,kind),"delta"]
            y = i+offset
            right.barh(y,delta,height=.225,color=col)
            right.annotate(f"{delta:+.5f}",(delta,y),xytext=(4 if delta>=0 else -4,-3),
                           textcoords="offset points",color=col,ha="left" if delta>=0 else "right",fontsize=10)
    right.set(xlim=(-.0043,.0066),xticks=[-.002,0,.002,.004],yticks=np.arange(4),
              yticklabels=["100–149","150–199","200–249","三折均值"],ylim=(3.49,-.53))
    right.axvline(0.,color="#8ca4b1",lw=1.)
    right.axhline(2.5,color="#b8cbd4",lw=1.,ls=":")
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8)
        ax.grid(axis="x",color=GRID)
        ax.set_axisbelow(True)
    fig.text(.045,.105,"左图统计训练集 250 个截面，括号内为对应侧触及次数。匿名价格由当日相对价格与可行格数估算，百分比是预设参照。",fontsize=10.5,color=TEXT)
    fig.text(.045,.052,"右图按日期间隔分组，分别以组内全部正负样本对为分母。两组增量须按各自样本对权重折算，不能直接相加。",fontsize=10.5,color=TEXT)
    fig.savefig(OUT/"extreme.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()
