"""Two plots for the final two sections. Only uses validation and event aggregates."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#152f47','text.color':'#152f47','xtick.color':'#466176','ytick.color':'#466176','pdf.fonttype':42})
here=Path(__file__).parent
navy='#152F47';teal='#00766D';red='#A1452C'
fig,ax=plt.subplots(figsize=(8.5,2.12));v=pd.read_csv(here/'val_daily.csv')
ax.set_xlim(249.5,274.55);ax.set_ylim(-.01,1.11)
ax.axvspan(258.5,264.5,color='#fbece6')
ax.plot(v.day,v.rate,'o-',lw=1.8,ms=4.2,color=navy,label='实际上涨占比')
ax.plot(v.day,v.pred,'s--',lw=1.55,ms=3.5,color=teal,label='模型平均预测')
ax.annotate('连续六天上涨不足两成',xy=(261.5,.2),xytext=(261.5,.91),ha='center',color=red,fontsize=9.5)
ax.set_yticks([0,.25,.5,.75,1]);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.set_xticks(range(250,275,2));ax.grid(axis='y',color='#dbe3e6',lw=.6);ax.set_axisbelow(True)
ax.tick_params(length=0,pad=5);ax.legend(loc='lower left',ncol=2,frameon=False,bbox_to_anchor=(0,1.0),borderaxespad=0.0)
fig.subplots_adjust(left=.075,right=.978,bottom=.17,top=.83)
fig.savefig(here/'prob246.pdf')
fig,ax=plt.subplots(figsize=(8.5,2.15))
for k,name,off,color,hatch in [('Train','训练期',-.16,navy,''),('Validation','历史验证期',.16,teal,'///')]:
    tab=pd.read_csv(here.parent/'V244'/(k+'_summary.csv')).query("arrow=='to_O' and state=='all' and side=='down'").set_index('metric')
    v=tab.loc[['same','haz1','haz2']].pp.to_numpy()
    ax.bar(np.arange(3)+off,v,width=.31,color=color,label=name,edgecolor='white',lw=.7,hatch=hatch)
    for x,z in enumerate(v):ax.text(x+off,z+(.045 if z>=0 else -.05),f'{z:+.2f}',color=color,ha='center',va='bottom' if z>=0 else 'top',fontsize=10)
ax.set_xticks(np.arange(3),['冲击当日','当日仍涨，下一日','两日仍涨，再下一日'])
ax.set_ylim(-1.0,4.9);ax.set_yticks([0,1,2,3,4]);ax.grid(axis='y',color='#dbe3e6',lw=.55);ax.set_axisbelow(True)
ax.axhline(0,color='#68818c',lw=.7)
ax.legend(loc='upper right',ncol=2,frameon=False)
ax.tick_params(length=0);ax.set_ylabel('转弱概率差（百分点）')
fig.subplots_adjust(left=.08,right=.98,bottom=.18,top=.98)
fig.savefig(here/'events246.pdf')
