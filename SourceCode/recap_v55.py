"""Generate a standalone Chinese comparison page from the versioned CSVs."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path("Results")
def rows(file):
    return pd.read_csv(ROOT/file).to_dict("records")

archive = rows("V53/archive.csv")
spacing = rows("V53/spacing.csv")
segments = rows("V55/segments25.csv")
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一模型，为什么相差 0.20？</title>
<style>
*{box-sizing:border-box}body{margin:auto;background:#f4f5f3;color:#17304b;font:16px/1.6 "Microsoft YaHei",sans-serif;max-width:1120px;padding:28px 3%;font-variant-numeric:tabular-nums}
section{background:white;padding:22px 26px;margin:18px 0;border:1px solid #dbe2e5;border-radius:14px}
h1{font-size:clamp(24px,4.2vw,40px);margin:4px 0}h2{font-size:20px;margin:0 0 8px}
p{margin:8px 0 14px}small,footer{color:#536b7d}b,header small{color:#006b60}strong{color:#ad471d}
.row{display:grid;grid-template-columns:92px 1fr 78px 78px 78px;align-items:center;gap:10px;padding:7px 0;border-bottom:1px solid #edf0f1}
.row:last-child{border:0}.row span{text-align:right}.track{height:15px;position:relative;background:#e9eef0;border-radius:3px}
.bar{position:absolute;height:100%;background:#13837a;border-radius:3px}.tick{position:absolute;height:21px;width:3px;top:-3px;background:#0c2f5a}
.warn{background:#fff5ec}.scroll{overflow:auto}.rows{min-width:590px}
select{font:inherit;color:#123958;border:1px solid #9ab2bd;border-radius:6px;padding:5px 10px;margin-bottom:10px}
#interval{display:grid;grid-template-columns:repeat(9,1fr);min-width:660px;text-align:center;gap:5px}
.rail{height:106px;background:linear-gradient(#f5f7f7 49.5%,#8da0ae 49.5% 50.5%,#f5f7f7 50.5%);position:relative}
.rail i{position:absolute;left:28%;width:44%}
@media(max-width:680px){section{padding:16px}body{padding:16px 3%}}
</style><header><small>社会经济网络　/　V53 至 V55　/　2026.12.16</small>
<h1>同一个 V21，为什么相差 0.20？</h1>
<p>六段历史回测平均 <b>0.55509</b>，官方验证 <strong>0.75783</strong>，归档公榜 0.64605。三者对应不同日期和样本。</p></header>
<section><h2>01　把同日股票全部打成相同分</h2>
<p>每段 25 天。<b>绿色条是完整模型</b>，深色竖线是每天只保留 V21 均分。横轴从 0.45 到 0.80。最后一列单独衡量同一天内的选股顺序。</p>
<div class="scroll"><div class="rows" id="periods"><div class="row"><small>日期编号</small><small>整体 ROC-AUC</small><span>完整</span><span>仅均分</span><span>日均</span></div></div></div>
<p>验证期仅用每日均分就有 0.75908。整体分数高，仍可能掩盖个股排序出错。第 250 至 274 日为官方验证，其他行来自三个训练期回测窗口。</p></section>
<section><h2>02　哪种本地指标选对了历史版本？</h2>
<label for="metric">切换排序依据　</label><select id="metric"><option value="auc">连续 50 日</option><option value="sparse">固定间隔 12 日</option><option value="daily">日均 AUC</option><option value="validation">官方验证</option><option value="frozen">冻结回测</option></select>
<div id="match"></div><div class="scroll"><div class="rows" id="models"></div></div>
<small>条形长度按当前指标的最小值和最大值缩放。只包含能对齐历史预测与公榜的 11 版。相同分数取并列名次，55 次两两比较共享模型。</small></section>
<section><h2>03　换一个日期间隔，结论就可能翻转</h2>
<p>V52 仅离散度版相对 V21 的整体 AUC 差值。每个间隔遍历所有起点偏移后取平均。</p>
<div class="scroll"><div id="interval"></div></div>
<p><strong>间隔 10 至 13 日均落后</strong>，其余五种间隔均领先。没有证据可以由此推断真实测试集的抽样规则。</p></section>
<footer>数据来源为项目 V36、V52 至 V55 归档。页面离线运行，没有调用 Kaggle 或外部服务。</footer>
<script>
const archive=ARCHIVE,segments=SEGMENTS,steps=SPACING;
const by=id=>document.getElementById(id), fmt=x=>x.toFixed(5);
for(const r of segments){
by('periods').innerHTML+='<div class="row '+(r.first===250?'warn':'')+'">'+r.first+'–'+r.last+
'<div class="track"><div class="bar" style="width:'+((r.full-.45)/.35*100)+'%"></div><div class="tick" style="left:'+((r.market-.45)/.35*100)+'%"></div></div><span>'+fmt(r.full)+'</span><span>'+fmt(r.market)+'</span><span>'+fmt(r.daily)+'</span></div>'}
function redraw(){
const key=by('metric').value, a=[...archive].sort((x,y)=>y[key]-x[key]), hi=a[0][key],lo=a.at(-1)[key];
let n=0,t=0;for(let i=0;i<a.length;i++)for(let j=i+1;j<a.length;j++){if(a[i][key]-a[j][key]<=1e-9)t++;else if(a[i].public>a[j].public)n++}
by('match').innerHTML='<b>55 对中选对 '+n+' 对</b>，本地并列 '+t+' 对。';
by('models').innerHTML='<div class="row"><small>版本</small><small>本地指标</small><span>本地</span><span>公榜</span><span>公榜序位</span></div>'+
a.map(r=>'<div class="row '+(r.model==='V21'?'warn':'')+'"><small>'+r.model+'</small><div class="track"><div class="bar" style="width:'+(100*(r[key]-lo)/(hi-lo))+'%"></div></div><span>'+fmt(r[key])+'</span><span>'+fmt(r.public)+'</span><span>'+(1+a.filter(z=>z.public>r.public).length)+'</span></div>').join('')}
by('metric').onchange=redraw;redraw();
by('interval').innerHTML=steps.map(r=>'<div>'+r.step+' 日<div class="rail"><i style="height:'+Math.abs(r.phase*2700)+'%;'+(r.phase>0?'bottom:50%;background:#13837a':'top:50%;background:#bb542d')+'"></i></div><small>'+(r.phase>0?'+':'')+fmt(r.phase)+'</small></div>').join('')
</script></html>"""
for key,val in [("ARCHIVE",archive),("SEGMENTS",segments),("SPACING",spacing)]:
    page = page.replace(key,json.dumps(val,allow_nan=False))
(ROOT/"V55"/"review.html").write_text(page,encoding="utf-8")
