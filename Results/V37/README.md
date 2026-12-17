# V37　隔夜和日内波动来源

2026-12-16 按[既定方案](protocol.md)续跑。[汇总](summary.csv) · [逐折](folds.csv) · [日度特征](features.csv) · [来源互换对照](swaps.csv)

单独的市场回归加入日内波动占比后，整体 AUC 从 0.550547 到 0.554800，增量 +0.004253。这个增量的参照是同一市场回归去掉来源项。V21 加同一来源修正后仅 +0.000086。间隔至少 12 日的跨日对 −0.000150，四日组合平均 −0.000558，固定 12 日 −0.001320，未通过既定筛选，未开启官方验证。来源变量随后在 [V46](../V46/README.md) 的独立模型中再检验一次。

在项目根目录依次运行 `.\.venv\Scripts\python.exe -B SourceCode/test_overnight_v37.py` 和 `.\.venv\Scripts\python.exe -B SourceCode/evaluate_v37.py`。七项测试通过。训练核查记录见 [实验文件](../../experiments/overnight_v37.json)。
