"""Compact visual summary of V56. Rebuild after test_v56.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
path=Path("Results/V56")
df=pd.read_csv(path/"raw_check.csv")
v=pd.read_csv(path/"levels.csv").tail(25)
ref=np.sort(df.legacy.iloc[:249])
p=(np.searchsorted(ref,df.legacy)+np.searchsorted(ref,df.legacy,side="right"))/(2*len(ref))
trend=ndtri(p.clip(.001349898,.998650102))*np.tanh(df.persistence.clip(lower=0)/.05)
np.testing.assert_allclose(trend.iloc[-25:],v.P,atol=1e-8)
ink,green,red,muted="#122E44","#007C73","#C35427","#536A7D"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False,
                     "text.color":ink,"xtick.color":muted,"ytick.color":muted,"font.size":10})
fig=plt.figure(figsize=(11.4,6.8))
fig.text(.06,.926,"同一趋势信号，在验证期密集出现",fontsize=21,weight="bold")
fig.text(.06,.873,"固定以训练日 0–248 为参照。绝对值达到 2 的天数，训练期为 3 / 249，验证期为 11 / 25。",color=muted,fontsize=11)
def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis="y",color="#E0E8EB")
    ax.set_axisbelow(True)
for bounds,sl,title in [([.07,.548,.57,.213],slice(0,249),"Train  ·  249 日"),([.70,.548,.26,.213],slice(250,275),"Validation  ·  25 日")]:
    ax=fig.add_axes(bounds)
    style(ax)
    t=trend.iloc[sl]
    ax.set_title(title,loc="left",pad=10,fontsize=11,weight="bold")
    ax.vlines(t.index,0,t,color=np.where(t.abs()>=2,red,green),linewidth=1.7 if len(t)>25 else 5)
    ax.set_ylim(-3.15,3.15)
    ax.set_yticks([-2,0,2])
    ax.set_xlim(t.index.min()-1,t.index.max()+1)
    ax.set_xticks([0,50,100,150,200,248] if len(t)>25 else [250,256,262,268,274])
fig.text(.06,.427,"同日个股次序固定后，验证整体 AUC 仍相差 0.159",fontsize=15,weight="bold")
fig.text(.06,.383,"验证期内按每天的预测均分从低到高排名，和次日真实上涨比例的排名比较。名次越高，行情越强。",color=muted)
ax=fig.add_axes([.07,.139,.89,.164])
style(ax)
ax.bar(v.date_enc,v.actual.rank(),width=.76,color="#DCE5EC",label="真实上涨比例")
for col,c,marker in [("V21",green,"o"),("V52",red,"s")]:
    ax.plot(v.date_enc,v[col].rank(),color=c,label=col+" 均分",marker=marker,ms=4,lw=1.7)
ax.set_yticks([1,13,25])
ax.set_xlim(249.25,274.75)
ax.set_xticks(v.date_enc)
ax.legend(ncols=3,frameon=False,loc="lower left",bbox_to_anchor=(0,1),borderaxespad=0,fontsize=9)
fig.text(.06,.038,"V56   /   日期编号仅表示顺序。上方两图的横轴比例不同。阈值用于事后诊断，未用来调参或生成提交。",fontsize=9,color=muted)
fig.savefig(path/"contrast.png",dpi=126)
