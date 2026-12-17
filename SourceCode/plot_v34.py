"""只读取已固定的 V34 训练统计。"""
import os
from pathlib import Path
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["MPLCONFIGDIR"] = str(Path("outputs/v34/mpl").resolve())
Path(os.environ["MPLCONFIGDIR"]).mkdir(exist_ok=True,parents=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd

OUT = Path("Results/V34")
TEAL,ORANGE,INK,TEXT,GRID = "#13766e","#b34d23","#183449","#506879","#d7e3e8"


def draw():
    path = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts/msyh.ttc"
    family = FontProperties(fname=path).get_name() if path.exists() else "Noto Sans CJK SC"
    plt.rcParams.update({"font.family":family,"axes.unicode_minus":False,"text.color":INK,
                         "xtick.color":TEXT,"ytick.color":TEXT,"axes.labelcolor":TEXT,"font.size":11})
    fig = plt.figure(figsize=(14,7.25),facecolor="white")
    fig.text(.045,.928,"用收盘估值比较谁在领涨，当日涨跌也会进入估值",fontsize=20,weight="bold")
    fig.text(.045,.852,"250 个截面中，剥离当天价格变化后，高估值相对领涨的数值每天都更低。平均上涨率差从 +1.27 降至 +0.12 个百分点。",fontsize=12,color=TEXT)
    fig.text(.045,.761,"同日上涨率差（百分点）",fontsize=13.5,weight="bold")
    fig.text(.263,.761,"●  剥离价格后",fontsize=10.5,color=TEAL)
    fig.text(.383,.761,"●  收盘估值",fontsize=10.5,color=ORANGE)
    left = fig.add_axes([.12,.235,.355,.437])
    g = pd.read_csv(OUT/"pressure.csv").iloc[:6]
    for i,row in g.iterrows():
        a,b = 100*row.A_mean,100*row.raw_mean
        left.hlines(i,a,b,color="#bacdd5",lw=2.4,zorder=1)
        for x,col,sign in ((a,TEAL,-1),(b,ORANGE,1)):
            left.scatter(x,i,s=68,color=col,edgecolor="white",zorder=3)
            left.annotate(f"{x:+.2f}",(x,i),xytext=(8*sign,-3),textcoords="offset points",
                          color=col,fontsize=10,ha="left" if sign==1 else "right")
    left.set(xlim=(-1.19,2.35),xticks=[-1.,0.,1.,2.],yticks=np.arange(6),
             yticklabels=["0–49","50–99","100–149","150–199","200–249","全部 250 日"],ylim=(5.5,-.5))
    left.axhline(4.5,color="#b8cbd4",lw=1.,ls=":")
    fig.text(.521,.761,"相对 V21 的 AUC 增量",fontsize=13.5,weight="bold")
    fig.text(.715,.761,"●  高估值偏好 A",color=TEAL,fontsize=10.5)
    fig.text(.85,.761,"●  交互项 J",color=ORANGE,fontsize=10.5)
    right = fig.add_axes([.627,.235,.325,.437])
    summary = pd.read_csv(OUT/"summary.csv").set_index("model")
    for i,name in enumerate(("delta_pooled","delta_sparse12","delta_long12","four","frozen_sparse","offset")):
        for tag,col,offset in (("V21+A",TEAL,-.175),("V21+J",ORANGE,.175)):
            x = summary.loc[tag,name]
            y = i+offset
            right.barh(y,x,color=col,height=.225)
            right.annotate(f"{x:+.5f}",(x,y),xytext=(4 if x>0 else -4,-3),textcoords="offset points",
                           color=col,fontsize=9.5,ha="left" if x>0 else "right")
    right.set(xlim=(-.0056,.00218),xticks=[-.004,-.002,0.,.002],yticks=np.arange(6),
              yticklabels=["滚动整体","固定 12 日","长间隔","四日组合","冻结固定 12 日","平移整体"],ylim=(5.5,-.5))
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8)
        ax.grid(axis="x",color=GRID)
        ax.set_axisbelow(True)
        ax.axvline(0.,color="#8ca4b1",lw=1.)
    fig.text(.045,.105,"左图在同规模、同估值可见状态、前四日上涨次数相同的股票间，比较估值位置每高一个标准差时的当日上涨率差。",fontsize=10.5,color=TEXT)
    fig.text(.045,.052,"右图沿用各训练前缀估计的方向，保持日内个股顺序。J 衡量高估值偏好是否集中在近期偏强股票。所有统计只用 Train。",fontsize=10.5,color=TEXT)
    fig.savefig(OUT/"style.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()
