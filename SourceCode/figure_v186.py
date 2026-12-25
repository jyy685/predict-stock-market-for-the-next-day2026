"""Project research figure for cross-period diagnostics."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
D=Path('Results/V186')
def run():
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
      'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
      'ytick.major.size':0,'xtick.major.size':0,'text.color':'#17324A','axes.labelcolor':'#17324A',
      'ytick.color':'#456075','xtick.color':'#456075','axes.titleweight':'bold','axes.titlepad':14})
    a=pd.read_csv('Results/V179/daily.csv',index_col=0)
    s=pd.read_csv('Results/V183/signals.csv',index_col=0)
    l=pd.read_csv('Results/V175/evaluation.csv',index_col=0)
    y=l.p/l.n
    fig=plt.figure(figsize=(13,8.3))
    grid=fig.add_gridspec(2,2,left=.075,right=.965,bottom=.135,top=.815,wspace=.27,hspace=.56,height_ratios=[1,1.12])
    left=fig.add_subplot(grid[0,0]);rt=fig.add_subplot(grid[0,1]);ax=fig.add_subplot(grid[1,:])
    ink='#37527B';teal='#008173';warm='#BA4C2E'
    fig.text(.06,.935,'换手率与涨跌幅的关系如何随市场阶段变化',fontsize=22,weight='bold')
    fig.text(.06,.883,'V174 与 V181 的历史回放     /     训练期 0–249    ·    验证期 250–274    ·    只用当日截面构造信号',color='#53697A',fontsize=12)
    for q in [left,rt,ax]:q.grid(axis='y',color='#E0E8EF',linewidth=.8);q.set_axisbelow(True)
    left.set_title('同一换手组内，涨跌幅排名的方差',loc='left')
    for df,name,color,fmt in [(a.iloc[:250],'训练期',ink,'o-'),(a.iloc[250:],'验证期',teal,'s--')]:
        left.plot(range(1,11),df[[f'v{i}' for i in range(10)]].mean(),fmt,label=name,color=color,lw=2.3,ms=5)
    left.set(xticks=range(1,11),xlabel='换手率十等分组（低 → 高）',ylim=(.1,.67))
    left.legend(frameon=False,ncol=2,loc='upper left')
    rt.set_title('验证日排在历史日之前的比例',loc='left')
    keep=['V174','V177','all','high','two_fields']
    drift=pd.read_csv('Results/V183/drift.csv').query('start==250').set_index('key')
    z=drift.loc[keep,'higher'].to_numpy()
    rt.bar(np.arange(5),z,width=.6,color=[ink,ink,teal,teal,teal])
    rt.axhline(.515,color=warm,ls='--',lw=1.4)
    rt.plot([2.46,2.93],[.96,.96],color=warm,ls='--',lw=1.4)
    rt.text(3.02,.96,'实际 51.50%',color=warm,ha='left',va='center',fontsize=10)
    for j,v in enumerate(z):rt.text(j,v+.018,f'{v:.2%}',ha='center',fontsize=10)
    rt.set(xticks=range(5),xticklabels=['V174','V177','零涨跌','高换手','全体众数'],ylim=(0,1.07))
    rt.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_title('逐日信号相对各自历史中位数的位置',loc='left')
    d=np.arange(250,275)
    def transform(v):
        t=v.iloc[:249];return (v.iloc[250:].to_numpy()-t.median())/(t.quantile(.75)-t.quantile(.25))
    p,q=transform(s.V174),transform(s['all'])
    ax.axhline(0,color='#728399',lw=1.3)
    ax.vlines(d,p,q,color='#CCD8E2',lw=1.7)
    ax.scatter(d,p,label='V174',color=ink,marker='o',s=40,zorder=3)
    ax.scatter(d,q,label='V181 零涨跌',color=teal,marker='s',s=40,zorder=3)
    for i in d:
        if y[i]<=.2 or y[i]>=.8:ax.text(i,-.15,'跌' if y[i]<=.2 else '涨',color=warm if y[i]<=.2 else ink,weight='bold',ha='center',transform=ax.get_xaxis_transform())
    ax.set(xticks=d,xlim=(249.4,274.6),ylabel='距中位数的四分位距倍数')
    ax.legend(frameon=False,ncol=2,loc='upper left')
    fig.text(.075,.033,'上左的收益排名缩放至 [−1, 1]。上右比较 5,000 对日期。下图以 0–248 日作参照，日期下方标出次日普涨（≥80%）或普跌（≤20%）。',fontsize=10,color='#53697A')
    fig.savefig(D/'diagnostics.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':run()
