"""Read-only local diagnostics for the frozen forecasts."""
import pandas as pd,json
from pathlib import Path
D=Path('Results/V245')
def get(k):
    def read(v,s):return pd.read_csv(Path(f'Results/V{v}/{k}_{s}.csv'))
    g=read(242,'pairs'); a=read(243,'pred'); b=read(245,'summary')
    return dict(g=g.to_dict('records'),loss=a[['day','gain']].sort_values('gain',ascending=False).values.tolist(),b=b[b.side=='down'].set_index('group').gain.to_dict())
data=[get(k) for k in ['Train','Validation']]
html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>网络先后与转向 · 历史复核</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f0;color:#172e39;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}main{max-width:1190px;margin:auto;padding:28px 3%}section{background:white;padding:20px 24px;border:1px solid #d9e1e1;border-radius:12px;margin-top:16px}h1,h2,h3,p{margin:0 0 8px}h1{font-size:clamp(25px,3vw,34px)}h2{font-size:20px}h3{font-size:16px}small,p{color:#506575}header{font-size:13px;letter-spacing:2px;color:#087969;font-weight:700}button{background:#e1e9e8;border:0;padding:8px 16px;border-radius:6px;color:#214953;cursor:pointer;font:inherit}button[aria-pressed=true]{color:white;background:#135d60}nav{display:flex;gap:6px;margin:16px 0}#maps,.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px}#maps{margin:16px 0}.grid{grid-template-columns:1fr 1fr}table{border-spacing:3px;width:100%;table-layout:fixed;font-size:14px}th{font-size:13px;font-weight:500}th:first-child{width:45px}td{text-align:center;height:40px;border-radius:4px}td[data-k]{cursor:pointer}td[data-k]:hover,td.sel{outline:2px solid #263d50}#detail{background:#f2f6f7;padding:12px 16px;border-radius:6px}b{color:#0d625d}.neg{color:#af422d}.bar{display:flex;align-items:center;gap:8px;font-size:14px;margin:9px 0}.track{flex:1;background:#edf2f4;height:12px;position:relative;border-radius:3px}.track:after{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:#66818b}.bar span{width:102px}.bar strong{width:80px;text-align:right}.track i{position:absolute;height:100%}input{width:100%;accent-color:#0d766c}output{font-size:23px;font-weight:650}footer{font-size:13px;color:#506575;margin-top:18px}@media(max-width:930px){#maps,.grid{grid-template-columns:1fr}section{padding:16px}main{padding:16px 3%}table{max-width:490px;margin:auto}button{padding:8px;font-size:14px}}
</style>
<main><header>社会经济网络研究　 /　 V241 — V245</header>
<h1>谁先转向，谁会跟随？</h1>
<p>同日转向关联明显。加入市场状态后，组间领先关系未能在两个时期稳定降低预测误差。</p>
<nav><button onclick="render(0)">训练期前推 · 150 日</button><button onclick="render(1)">历史验证 · 25 日</button></nav>
<section><h2>市场状态会改变哪些群体的预测价值？</h2>
<p>行是信息来源，列是预测目标。数字为保留该来源的动态对比后减少的均方误差，单位为百万分之一。<b>青色为改善</b>，<b class=neg>橙色为恶化</b>。颜色深度在绝对值 150 处饱和。</p>
<small>普　普通股　 ·　 大　仅大市值　 ·　 联　仅高关联度　 ·　 双　双高　｜　点选任意单元格对照两个时期</small>
<div id=maps></div><div id=detail aria-live=polite></div>
<small>固定当日成员。每组目标分别保留另外两来源的差值，移除指定来源相对它们的动态信息。此处衡量预测贡献，无法推断因果或同向跟随。共 36 个探索性比较。</small></section>
<div class=grid><section><h2>V240 的排序增益来自哪里？</h2><p>对今天上涨的普通股，拆分次日转弱排序的 AUC 增益。各类按当日正负样本对占比加权后再按日平均。</p><div id=bars></div><small id=desc></small></section>
<section><h2>动态网络结论对单日有多敏感？</h2><p>在 V243 市场模型中，依次删去误差改善最大的日期。仅重算历史平均，不重新训练。</p><label>删去最强 <b id=num></b> 天<input id=slider type=range min=0 max=5 value=0 step=1 oninput="stress()"></label><br><span>剩余日期的平均误差改善</span><br><output id=result></output><p id=dates></p><small>这是刻意施加的不利情景。正数表示加入网络方向与状态的交互后误差下降。</small></section></div>
<footer>状态按当日有效股上涨占比划分。弱市 ≤ 1/3，强市 ≥ 2/3，其余为混合市。验证期已复用，仅作历史复核。V240 跨图样本从 251 日开始，单类日无法计算 AUC。所有数据内嵌，离线可读。</footer></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), names={O:'普通股',S:'仅大市值',A:'仅高关联度',B:'双高'}, short={O:'普',S:'大',A:'联',B:'双'}, groups=Object.keys(names), states={weak:'弱市',mixed:'混合市',strong:'强市'};
let idx=0,sel='weak,O,S';
const fmt=(v,n=6)=>(v>0?'+':'')+v.toFixed(n), info=(i,k)=>data[i].g.find(r=>[r.state,r.source,r.dest].join(',')===k);
function choose(k){
 sel=k;const [q,a,b]=k.split(',');
 document.querySelectorAll('td[data-k]').forEach(t=>t.classList.toggle('sel',t.dataset.k===k));
 $('detail').innerHTML='<strong>'+states[q]+' · '+names[a]+' → '+names[b]+'</strong>　'+[0,1].map(i=>{const r=info(i,k);return (i?'验证':'训练')+' '+fmt(1e6*r.gain,2)+'（'+r.n+' 日，'+r.wins+'/'+r.folds+' 窗改善）'}).join('　');
}
function render(i){
 idx=i;document.querySelectorAll('nav button').forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
 let h='';for(const [q,label] of Object.entries(states)){
 h+='<div><h3>'+label+' · '+info(i,q+',O,S').n+' 日</h3><table><tr><th>源↘</th>'+groups.map(x=>'<th>'+short[x]+'</th>').join('')+'</tr>';
 for(const a of groups){h+='<tr><th>'+short[a]+'</th>';for(const b of groups){
 if(a===b){h+='<td>—</td>';continue}
 const k=[q,a,b].join(','),v=info(i,k).gain*1e6;
 h+='<td role="button" tabindex=0 aria-label="'+label+names[a]+'到'+names[b]+'" data-k="'+k+'" style="background:rgba('+(v>0?'23,160,140,':'240,126,75,')+(.065+.47*Math.min(Math.abs(v)/150,1))+')">'+fmt(v,1)+'</td>'}h+='</tr>'}h+='</table></div>'}
 $('maps').innerHTML=h;document.querySelectorAll('td[data-k]').forEach(t=>{t.onclick=()=>choose(t.dataset.k);t.onkeydown=e=>{if(e.key==='Enter')t.click()}});choose(sel);
 const b=data[i].b;$('bars').innerHTML=Object.entries({cross:'不同路径之间',rebound:'昨天未涨组内',recent:'刚连涨两天组内',stay:'连涨三天组内'}).map(([k,label])=>{let v=b[k],w=Math.abs(v)*50000;return '<div class=bar><span>'+label+'</span><div class=track><i style="left:'+(v>=0?50:50-w)+'%;width:'+w+'%;background:'+(v>0?'#138579':'#d95e37')+'"></i></div><strong>'+fmt(v)+'</strong></div>'}).join('');
 $('desc').textContent='合计 '+fmt(b.all)+'，覆盖 '+(i?23:149)+' 个可计算日。';stress()
}
function stress(){const n=+$('slider').value,a=data[idx].loss,v=a.slice(n).reduce((s,x)=>s+x[1],0)/(a.length-n);$('num').textContent=n;$('result').textContent=fmt(v);$('result').style.color=v>0?'#0d625d':'#af422d';$('dates').textContent=n?'剔除日期编码 '+a.slice(0,n).map(x=>x[0]).join('、'):'保留所有日期'}
render(0)
</script></html>"""
(D/'review.html').write_text(html.replace('__DATA__',json.dumps(data,allow_nan=False)),encoding='utf-8')

