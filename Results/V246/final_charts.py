from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_curve,roc_auc_score
import matplotlib.pyplot as plt
d=Path('../期末收尾_20261222')
figpath=d/'审阅与编辑/撰写源文件/fig'
data=pd.read_csv(d/'验证检查/validation_scores.csv',float_precision='round_trip')
y=pd.read_parquet('Validation.parquet',columns=['sample_id','label','feature013','feature011','date_enc'])
y['sq']=((y.groupby('date_enc').feature013.rank()-.5)/y.groupby('date_enc').feature013.transform('size')-.5)**2
y['turn']=y.groupby('date_enc').feature011.rank()
day={k:-v.sq.corr(v.turn) for k,v in y.groupby('date_enc')}
y['V174']=y.date_enc.map(day)
t=data.merge(y,on=['date_enc','sample_id'],validate='1:1')
ink='#152F47';teal='#00766D';brick='#AB482E';steel='#547189';grid='#DAE3E7';grey='#6C7881'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':9.1,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AFBFC6','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.unicode_minus':True,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.linewidth':.6,'legend.frameon':False,'axes.axisbelow':True,'axes.titlelocation':'left','axes.titlesize':10.2,'axes.titlepad':8})
fig,(a,b)=plt.subplots(1,2,figsize=(6.35,2.28),gridspec_kw={'wspace':.32})
for name,c,ls in [('V19',steel,'-'),('V246_C',teal,'-'),('V174',brick,'--')]:
    f,s,_=roc_curve(t.label,t[name])
    print(name,roc_auc_score(t.label,t[name]))
    a.plot(f,s,color=c,lw=1.3,ls=ls,label=name.replace('_','-'))
a.plot([0,1],[0,1],lw=.9,ls=':',color=grey)
a.set(xlim=(0,1),ylim=(0,1),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1],xlabel='假阳性率',ylabel='真阳性率')
a.legend(loc='lower right',fontsize=8,borderaxespad=.2)
a.set_title('验证集 ROC 曲线')
u=pd.read_csv(d/'验证检查/validation_daily.csv').query("model=='V246_C'")
b.bar(u.date_enc,u.daily_auc-.5,bottom=.5,color=np.where(u.daily_auc<.5,brick,teal),width=.75)
b.axhline(.5,lw=.7,color=ink)
b.set(xlim=(249,275),ylim=(.28,.86),xticks=[250,256,262,268,274],yticks=[.3,.4,.5,.6,.7,.8],xlabel='预测日编码')
b.set_title('V246-C 的单日 AUC')
for i in [259,265,272]:
    v=u.loc[u.date_enc==i,'daily_auc'].iloc[0]
    b.text(i,v+(.01 if v>.5 else -.013),str(i),fontsize=8,color=teal if v>.5 else brick,va='bottom' if v>.5 else 'top',ha='center')
for ax in (a,b):ax.grid(axis='y',color=grid,linewidth=.6)
fig.savefig(figpath/'roc.pdf',bbox_inches='tight',pad_inches=.035)
