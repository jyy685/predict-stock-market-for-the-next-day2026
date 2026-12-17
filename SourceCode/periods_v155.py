"""Offline decomposition of gains. Each pair of day blocks is counted once."""
from pathlib import Path
import numpy as np
import pandas as pd
from lattice_v143 import read
from verify_v136 import ref
OUT=Path('Results/V155')
def run():
    t=ref('long_early')
    d=t.days
    den=t.den*(abs(d[:,None]-d[None,:])>=12)
    f=read('Results/V154/early.csv')
    assert np.array_equal(f.index,d)
    audit=read(OUT/'audit.csv')
    blocks=list(range(50,275,25))
    names=[f'{i}–{i+24}' for i in blocks]
    rows=[]
    html="""<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>跨时期市场排序</title><style>
body{margin:32px auto;padding:0 22px;max-width:1110px;background:#f6f6f2;color:#182e3b;font:16px/1.65 'Microsoft YaHei',sans-serif}
h1{font-size:29px;margin:0} small{letter-spacing:2px;color:#176556}summary{cursor:pointer;font-size:20px;font-weight:bold}
table{width:100%;border-spacing:3px;font:14px/1.5 Consolas,monospace}td,th{padding:10px 3px;text-align:center;min-width:73px;border-radius:4px}th{background:#e4eae9}
details{margin:12px 0;padding:16px;background:white;border-radius:10px}div{overflow:auto}a{color:#035854}td:hover{outline:2px solid #174659}
</style><small>V155　市场排序研究　/　2026-12-17</small><h1>哪些时期之间最容易排错</h1>
<p>50–274 日按 25 日分段，只比较相距至少 12 个交易日的日期。表中为各组合对相对 V122 的总 AUC 差贡献，单位为万分之一。绿色代表领先，橙色代表落后。上下两种正负方向已合并，故每个组合只列一次。鼠标悬停可查看该组自身的分差。</p>
<p>50–249 属于训练段，250–274 属于验证段。所有分量的标度只用 0–48 日校准。表内按实际股票配对数计权，某格绝对值大可能同时受到覆盖数量和排序影响。</p>"""
    for method,title in [('interp','分位插值'),('cauchy','柯西映射')]:
        v=f[method].to_numpy()
        gain=(.5+.5*np.sign(v[:,None]-v[None,:]))*den-(den>0)*t.wins[0]
        total=den.sum()
        assert np.isclose(gain.sum()/total,audit.loc[method,'delta'])
        html+='<details open><summary>'+title+f'　总分差 {gain.sum()/total:+.5f}</summary><div><table><tr><th>日期</th>'+''.join('<th>'+k+'</th>' for k in names)+'</tr>'
        idx=(d-50)//25
        for i,k in enumerate(names):
            html+='<tr><th>'+k+'</th>'
            for j in range(9):
                if j<i:
                    html+='<td></td>'
                    continue
                m=(idx[:,None]==i)&(idx[None,:]==j)
                m=m|m.T
                within=gain[m].sum()/den[m].sum()
                a=gain[m].sum()/total
                rows.append(dict(method=method,block1=blocks[i],block2=blocks[j],contribution=a,local_delta=within))
                color='35,160,126' if a>=0 else '235,137,71'
                html+=f'<td title="该组分差 {within:+.5f}" style="background:rgba({color},{min(.78,.06+abs(a)*80):.3f})">{a*10000:+.1f}</td>'
            html+='</tr>'
        html+='</table></div></details>'
    html+='<p><a href="README.md">研究说明</a> · <a href="periods.csv">未舍入数据</a> · <a href="delete.csv">逐块删除</a></p></html>'
    z=pd.DataFrame(rows)
    np.testing.assert_allclose(z.groupby('method').contribution.sum().sort_index(),audit.delta.sort_index(),atol=1.e-12,rtol=0)
    z.to_csv(OUT/'periods.csv',index=False)
    (OUT/'periods.html').write_text(html,encoding='utf-8')
    print(z.iloc[:45].nsmallest(3,'contribution'))
    print(z.iloc[:45].nlargest(3,'contribution'))
if __name__=='__main__':run()

