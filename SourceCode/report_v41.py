"""Build a self-contained offline V41 research figure from daily aggregate results."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path("Results/V41")


def data():
    days = pd.read_csv(ROOT/"day_mechanism.csv")
    degree = pd.read_csv(ROOT/"degree.csv")
    out = {}
    for kind in ["analyst","holder"]:
        base = days.loc[days.layer==kind].sort_values("date_enc")
        tight = degree.loc[degree.layer==kind].sort_values("date_enc")
        assert len(base)==len(tight)==250
        out[kind] = [base.moran.tolist(),base.moran_null.tolist(),base.moran_max.tolist(),
                     tight.null.tolist(),tight.filter(regex="^rep").max(axis=1).tolist()]
    folds = pd.read_csv(ROOT/"folds.csv")
    exact = pd.read_csv(ROOT/"exact.csv")
    out["scores"] = {}
    for name in ["sync","exact","core","both","lag_analyst","lag_holder","lag_both"]:
        if name=="exact":
            df = exact[exact.shuffle==0].rename(columns={"d_fixed":"d_sparse12"})
        else:
            df = folds[folds.model==name]
        part = df[df.period.isin(["100","150","200"])].sort_values("period")
        assert len(part)==3
        out["scores"][name] = part[["d_pooled","d_sparse12"]].T.to_numpy().tolist()
    return json.dumps(out,allow_nan=False,separators=(",",":"))


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同涨同跌，能提前一天看出来吗？ · V41</title>
<style>
:root{--ink:#162d39;--soft:#49616b;--line:#d9e1de;--pos:#02776c;--neg:#b3482b}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f6f6f1;font:15px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1080px;margin:0 auto;padding:34px 28px}header{display:flex;align-items:center;justify-content:space-between;border-bottom:2px solid var(--ink);padding-bottom:9px}
header b{letter-spacing:1px}header span,small,.muted{color:var(--soft);font-size:13px}h1{font-size:clamp(25px,4vw,40px);line-height:1.3;margin:22px 0 8px}
h2{font-size:20px;margin:0}p{margin:8px 0 12px}section{background:#fff;border:1px solid var(--line);border-radius:12px;padding:21px 24px;margin:16px 0}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:space-between}.tools{display:flex;gap:8px;flex-wrap:wrap}
select{border:1px solid #b4c8c4;background:#fff;color:var(--ink);border-radius:6px;font:inherit;font-size:14px;padding:6px}
label{font-size:13px;color:var(--soft)}#summary{font-weight:bold;color:var(--pos)}.num{font-variant-numeric:tabular-nums;font-family:Consolas,monospace}
svg{display:block;width:100%;overflow:visible;touch-action:pan-y}#series{cursor:crosshair}#tip{background:#f1f6f5;font-size:13px;padding:6px 10px;border-radius:4px;min-height:32px}
hr{margin:16px 0;border:0;border-top:1px solid var(--line)}strong{color:var(--pos)}.key{display:inline-block;vertical-align:middle;width:20px;border-top:3px solid #02776c;margin-right:6px}
.null{border-color:#946325;border-top-style:dashed;margin-left:18px}.badge{font-weight:bold;font-size:13px;color:#835123;background:#fbf0dc;padding:3px 10px;border-radius:5px}
footer{font-size:13px;color:var(--soft)}.lines{margin-top:14px;display:grid;grid-template-columns:126px 1fr 1fr;gap:9px 18px;align-items:center}
.lines>div{text-align:center;position:relative;min-height:26px} .track{background:linear-gradient(to right,transparent 49.8%,#ccd5d3 49.8%,#ccd5d3 50.2%,transparent 50.2%);overflow:hidden}
.track i{position:absolute;top:3px;bottom:3px;border-radius:2px;opacity:.23}.track span{z-index:2;position:relative;font-weight:bold}
@media(max-width:660px){main{padding:14px 10px}section{padding:14px}.lines{grid-template-columns:72px 1fr 1fr;gap:7px 4px;font-size:12px}header span{font-size:11px}header b{font-size:12px}
h2{font-size:17px}select{max-width:100%;font-size:13px}p{font-size:14px}#tip{font-size:12px}}
</style>
<main>
<header><b>社会经济网络　/　V41</b><span>训练集 · 250 个交易日 · 离线图表</span></header>
<h1>同涨同跌，能提前一天看出来吗？</h1>
<p>共同分析师网络里，股票当天的涨跌明显更同步。用这种同步性预测次日，改善幅度很小，而且取决于抽到哪些交易日。</p>
<section>
<div class="row"><h2>01　关联公司当天有多同步</h2><div class="tools">
<select id="layer" aria-label="选择关系"><option value="analyst">共同分析师</option><option value="holder">至少两名共同股东</option></select>
<select id="null" aria-label="选择置换分组"><option value="0">行业和市值相近</option><option value="1">再匹配网络连接程度</option></select>
</div></div>
<p id="summary" aria-live="polite"></p>
<div class="muted"><span class="key"></span>真实网络的 Moran’s I<span class="key null"></span>24 次随机对照均值</div>
<svg id="series" tabindex="0" role="img" aria-label="训练日同步度折线图，可用左右方向键查看单日值"></svg>
<div id="tip"></div>
<p class="muted">横轴为训练日编号。先扣除同行业、同市值组的平均上涨率，再衡量相连两端的涨跌是否一致。越高代表越同步。随机对照只在组内交换涨跌，保持原图。超过全部对照的天数用每一天的对照最大值计算。</p>
</section>
<section>
<div class="row"><h2>02　加入网络后，次日预测改善多少</h2>
<select id="method" aria-label="选择预测方法">
<option value="sync">网络同步度</option><option value="exact">扣除背景同步度（事后复核）</option>
<option value="core">核心与外围</option><option value="both">核心与同步度</option><option value="lag_analyst">分析师邻居补涨</option>
<option value="lag_holder">共同股东邻居补涨</option><option value="lag_both">两类邻居补涨</option></select></div>
<p class="muted">每个窗口 50 天。左列在全窗口对所有个股排序，右列按每 12 日取样的 12 个起点分别评分后取平均。两列均展示相对 V21 的 AUC 变化，绿色为提高，橙色为下降。</p>
<div id="grid" class="lines"></div>
<hr><div class="row"><span id="note"></span><span class="badge">未通过训练筛选</span></div>
</section>
<footer>本页汇总 2026 年 12 月 15 日的训练期实验。上下两图可独立选择。三折共 150 个预测日，此前也用于其他研究。固定间隔只是压力测试，不能完整复现竞赛抽样。未使用官方验证、测试标签或新提交。</footer>
</main>
<script>
const D=__DATA__, E=id=>document.getElementById(id), s=E('series'), num=(v,d=4)=>(v>0?'+':'')+v.toFixed(d);
let chosen=149;
function series(){
 const a=D[E('layer').value],k=+E('null').value,real=a[0],ref=a[1+2*k],top=a[2+2*k],
 n=real.filter((v,i)=>v>top[i]).length;
 E('summary').textContent='250 天中有 '+n+' 天，真实同步度超过了当日全部 24 次随机对照。';
 const w=Math.max(285,Math.round(s.clientWidth)),h=w<500?185:220,L=46,R=w-12;
 const x=i=>L+(R-L)*i/249, mn=Math.floor(Math.min(...real,...ref)*100)/100,mx=Math.ceil(Math.max(...real,...ref)*100)/100;
 const y=v=>10+(mx-v)*(h-39)/(mx-mn);
 s.setAttribute('viewBox','0 0 '+w+' '+h);
 let shape='';
 const line=(x1,y1,x2,y2,c)=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'"/>';
 const text=(a,b,t,orient)=>'<text x="'+a+'" y="'+b+'" fill="#49616b" text-anchor="'+orient+'" font-size="11" font-family="Consolas,monospace">'+t+'</text>';
 for(let j=Math.round(mn*100);j<=Math.round(mx*100);j++){
   if(j%2!==0 && j!==0)continue;
   shape+=line(L,y(j/100),R,y(j/100),j?'#e5ebe9':'#aebebf')+text(L-7,y(j/100)+4,(j/100).toFixed(2),'end');
 }
 for(let i of [0,50,100,150,200,249])shape+=text(x(i),h-8,i,'middle');
 for(let [arr,c,d] of [[real,'#02776c',''],[ref,'#946325','4 3']]){
   shape+='<polyline fill="none" stroke="'+c+'" stroke-width="1.55" stroke-dasharray="'+d+'" points="'+arr.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
 }
 s.innerHTML=shape+'<g id="pin"></g>';
 function show(i){
  chosen=Math.max(0,Math.min(249,i));const v=chosen;
  E('pin').innerHTML=line(x(v),10,x(v),h-28,'#4f6472')+'<circle cx="'+x(v)+'" cy="'+y(real[v])+'" r="3.5" fill="#02776c"/>';
  E('tip').textContent='第 '+v+' 日　真实 '+num(real[v])+'　随机均值 '+num(ref[v])+'　随机最高 '+num(top[v]);
 }
 s.onpointermove=e=>show(Math.round((e.clientX-s.getBoundingClientRect().left-L)*249/(R-L)));
 s.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(chosen+(e.key==='ArrowLeft'?-1:1))}};
 show(chosen);
}
function scores(){
 const mode=E('method').value, a=D.scores[mode].map(v=>[...v,v.reduce((a,b)=>a+b)/3]);
 let html='<b>预测日</b><div>连续窗口</div><div>每隔 12 日</div>';
 const max=Math.max(...a.flat().map(Math.abs));
 ['100–149','150–199','200–249','三折均值'].forEach((tag,i)=>{
   html+='<b>'+tag+'</b>';for(const scores of a){const v=scores[i],width=Math.abs(v)/max*49;
   html+='<div class="track num"><i style="background:'+(v>=0?'#018474':'#d9673c')+';width:'+width+'%;left:'+(v>=0?50:50-width)+'%"></i><span>'+num(v,6)+'</span></div>';}
 });
 E('grid').innerHTML=html;
 E('note').textContent=mode==='exact'?'按行业、市值和相近加权度精确扣除随机同步的期望。':mode.startsWith('lag')?'仅修正当日未上涨的个股，保持各日分数均值和标准差。':'仅修正各日均分，保留每一天的个股排序。';
}
for(let id of ['layer','null'])E(id).onchange=series;
E('method').onchange=scores;window.addEventListener('resize',series);series();scores();
</script></html>"""

if __name__=="__main__":
    (ROOT/"network.html").write_text(PAGE.replace("__DATA__",data()),encoding="utf-8")
