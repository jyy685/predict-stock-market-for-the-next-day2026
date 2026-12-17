"""Build a self-contained comparison using only aggregate experiment results."""
from pathlib import Path
import json
import pandas as pd

OUT = Path("Results/V42")
LABEL = {"V21":"既有基准","A":"无图 MLP","B":"GraphSAGE","C":"合并关系注意力","D":"R-GCN",
         "E":"多关系注意力","F":"加入市场节点","G":"动态分差","H":"E 的同行业置换",
         "E_random":"E 的跨行业置换","F_null":"F 的同行业置换","G_null":"G 的同行业置换",
         "F_self":"F 去掉经济网络","G_self":"G 去掉经济网络","E_deep":"两层多关系注意力",
         "G_pair":"跨日排序","G_joint":"联合损失","G_constant":"全局恒定分差",
         "G_no_industry":"去掉同行业","G_no_holder":"去掉共同股东","G_no_analyst":"去掉共同分析师",
         "G_random":"G 的跨行业置换","G_daily":"去掉低频财务列"}
PAGE=r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V42 · 训练与验证的分歧</title>
<style>
body{margin:0;color:#183341;background:#f1f4f6;font:15px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1080px;margin:auto;padding:24px 15px}section{background:white;border:1px solid #dbe3e9;border-radius:12px;padding:22px 26px;margin-bottom:18px}
h1,h2,p{margin:5px 0 10px}h1{font-size:clamp(20px,3vw,28px)}h2{font-size:19px}
p,small{color:#46606e}small{font-size:13px}.row{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
.tag{font-size:13px;font-weight:bold;color:#106e71;letter-spacing:1px}b{color:#ad421e}
svg{display:block;width:100%;height:auto;cursor:crosshair;touch-action:pan-y}svg text{font:13px "Microsoft YaHei",sans-serif}
#hint{font-size:14px;padding:7px 11px;background:#edf6f5;border-radius:5px;color:#245b5e;font-variant-numeric:tabular-nums}
select{padding:6px 9px;border:1px solid #c6d4db;border-radius:6px;background:white;color:inherit;font:inherit}
table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:8px 12px;text-align:right;font-variant-numeric:tabular-nums;border-bottom:1px solid #e7eef0}th{background:#eaf1f3;font-size:13px}td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}
tr.hi{background:#def4ed;font-weight:bold}tr.base{background:#ffede2}tr:hover{background:#f0f5fc}
.wrap{overflow:auto}footer{padding-left:8px;font-size:13px;color:#455a69}
@media(max-width:650px){section{padding:12px}main{padding:8px}p{font-size:14px}svg text{font-size:10px}td,th{padding:6px}}
</style>
<main>
<section id="figure">
<div class="row tag"><span>社会经济网络　/　V42　历史窗口检验</span><span>日均 ROC-AUC</span></div>
<h1>今天涨幅靠前的股票，明天还更容易涨吗？</h1>
<p>用当天涨跌幅给股票排序，逐日计算对次日上涨标签的 AUC，再取连续 25 日均值。官方验证为 <b>0.59299</b>，超过全部 226 个训练窗口。去掉验证期得分最高和最低的两天，均值仍为 0.59347。</p>
<svg id="plot" role="img" tabindex="0" aria-label="连续25个交易日的动量表现，使用方向键逐窗查看"></svg>
<div id="hint"></div>
<small>横轴按训练窗口起始日排列，最后的橙点为单独的官方验证。历史窗口相互重叠，不能按 226 次独立试验计算概率。比较不涉及测试集。</small>
</section>
<section><div class="row"><h2>相同日期下的模型比较</h2>
<select aria-label="实验组" id="which"><option value="main">主实验与对照</option><option value="full">全邻居推理</option><option value="extra">补充消融</option></select></div>
<p id="explain"></p>
<div class="wrap"><table><thead><tr><th>版本</th><th>方法</th><th>滚动整体</th><th>滚动日均</th><th>固定 12 日</th><th>四日组合</th><th>验证整体</th><th>验证日均</th></tr></thead><tbody id="grid"></tbody></table></div>
<p><small>滚动指标来自 100–149、150–199、200–249 三个窗口的等权平均。固定间隔按 12 个起点取平均。四日组合穷举每折所有相邻间隔至少 12 日的四天。验证期为第 250–274 日。</small></p></section>
<footer>2026 年 12 月 15 日 · 仅对历史数据评分。橙色为 V21，绿色为 V42-G。全部预测按行对齐，没有发起 Kaggle 提交。</footer>
</main>
<script>
const D=__DATA__,W=D.windows, $=id=>document.getElementById(id), svg=$('plot');
let selected=77;
function draw(){
 const w=Math.max(280,svg.clientWidth),mobile=w<570,h=mobile?242:316,
 r=w-(mobile?49:100),x=i=>39+(r-39)*i/225,y=a=>20+(h-57)*(.605-a)/.16,
 last=w-(mobile?24:53),ink='#184052',teal='#007d78',amber='#b6421a';
 svg.setAttribute('viewBox','0 0 '+w+' '+h);
 const text=(x,y,t,c=ink,pos='middle')=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="'+pos+'">'+t+'</text>';
 const line=(x,y,b,d,c,dash='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+b+'" y2="'+d+'" stroke="'+c+'" stroke-dasharray="'+dash+'"/>';
 const pt=(x,y,c)=>'<circle cx="'+x+'" cy="'+y+'" r="4.5" fill="'+c+'" stroke="white" stroke-width="1.3"/>';
 let parts='';
 for(let v of [.45,.475,.5,.525,.55,.575,.60]){
   if(mobile&&[.475,.525,.575].includes(v))continue;
   parts+=text(33,y(v)+4,v.toFixed(3),'#607885','end')+line(39,y(v),w-5,y(v),v===.5?'#728d9c':'#dbe6eb',v===.5?'4 3':'');
 }
 for(let i of (mobile?[0,75,150,225]:[0,25,50,75,100,125,150,175,200,225]))parts+=text(x(i),h-11,''+i);
 parts+='<polyline points="'+W.slice(0,226).map((a,i)=>x(i)+','+y(a.daily)).join(' ')+'" fill="none" stroke="'+teal+'" stroke-width="1.8"/>';
 parts+=text(x(77),y(W[77].daily)-13,'训练最高 0.52595',teal)+pt(x(77),y(W[77].daily),teal);
 parts+=line((r+last)/2,17,(r+last)/2,h-30,'#a6b7ba','3 4')+pt(last,y(W[226].daily),amber);
 parts+=text(last-10,y(W[226].daily)+4,'验证 0.59299',amber,'end')+text(last,h-11,'验证',amber);
 if(!mobile)parts+=text(48,y(.577),'训练集 · 226 个连续窗口',teal,'start');
 svg.innerHTML=parts+'<g id="mark"></g>';
 function show(i){
   selected=Math.max(0,Math.min(i,226));let u=W[selected],a=selected===226?last:x(selected),c=selected===226?amber:teal;
   $('mark').innerHTML=line(a,y(u.daily),a,h-30,c,'3 3')+pt(a,y(u.daily),c);
   $('hint').textContent='第 '+u.first+'–'+u.last+' 日　日均 AUC '+u.daily.toFixed(5)+'　有 '+u.days_positive+' 天高于 0.5';
 }
 svg.onpointermove=e=>{let a=e.clientX-svg.getBoundingClientRect().left;show(a>(r+last)/2?226:Math.min(225,Math.round((a-39)/(r-39)*225)))};
 svg.onkeydown=e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){show(selected+(e.key==='ArrowRight'?1:-1));e.preventDefault()}};
 show(selected);
}
function fill(){
 let kind=$('which').value;
 $('explain').textContent={main:'动态分差版 G 在主实验中滚动整体最高，仍落后 V21。',full:'保留抽样训练的参数，推理时使用所有当日边。G 的滚动整体 AUC 仅变化 −0.00009。',extra:'各版本均重新训练。删除分析师边后整体小幅上升，尚无证据表明该关系能稳定提高次日预测。'}[kind];
 $('grid').innerHTML=D[kind].map(r=>'<tr class="'+(r.model==='G'?'hi':r.model==='V21'?'base':'')+'"><td>'+r.model+'</td><td>'+D.names[r.model]+'</td>'+['pooled','daily','sparse12','four','val_pooled','val_daily'].map(k=>'<td>'+r[k].toFixed(5)+'</td>').join('')+'</tr>').join('');
}
$('which').onchange=fill;window.addEventListener('resize',draw);draw();fill();
</script></html>"""


def render():
    config = {"names":LABEL}
    for kind,filename in (("main","summary"),("full","full_summary"),("extra","extra_summary"),("windows","windows")):
        config[kind] = pd.read_csv(OUT/(filename+".csv")).to_dict("records")
    page = OUT/"compare.html"
    page.write_text(PAGE.replace("__DATA__",json.dumps(config,ensure_ascii=False,allow_nan=False)),encoding="utf-8")
    return page.resolve()


def check(page):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge",headless=True)
        tab = browser.new_page(viewport={"width":1150,"height":940},device_scale_factor=1.5)
        errors = []
        tab.on("pageerror",lambda ex:errors.append(str(ex)))
        tab.goto(page.as_uri())
        tab.locator("#figure").screenshot(path=str(OUT/"windows.png"))
        for w in (1150,375):
            tab.set_viewport_size({"width":w,"height":950})
            for k,n in (("main",17),("full",8),("extra",8)):
                tab.select_option("#which",k)
                assert tab.locator("#grid tr").count()==n
                assert "undefined" not in tab.inner_text("#grid")
            assert tab.evaluate("document.documentElement.scrollWidth")<=w
            tab.locator("#plot").focus()
            tab.keyboard.press("ArrowRight")
            print(w,tab.inner_text("#hint"))
        assert not errors,errors
        browser.close()


if __name__=="__main__":
    import sys
    path = render()
    if "--check" in sys.argv:
        check(path)
