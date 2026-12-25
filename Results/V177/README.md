# V177　上涨占比乘以换手集中度的反向标准分

2026-12-19 00:55:43 上传，00:56 确认 [Complete 0.66547](reported.csv)，比 V174 低 0.02697，比 V172 高 0.01032。公榜最高仍为 V174。未选择最终提交。读取 V174 冻结的均值与样本标准差，当日输出 sigmoid(2bz/4)，不引入任何新拟合系数，参数及当日信息口径见 [V176](../V176/README.md)。

[计划](protocol.md) · [程序](../../SourceCode/direction_v177.py) · [重算](audit.csv) · [参考期敏感性](pools.csv) · [整块重抽](resample.csv) · [冻结清单](freeze.json) · [核验](manifest.json) · [正式文件](Submission_V177_turnover_breadth.csv)

独立从原始面板重算秩相关和上涨比例，12 个窗口的逐行 AUC 与 V176 一致。40 种日期池、抽取数量及间距组合，每种均匀抽取 4096 组，平均增量均正。各池重合度高。固定前 49 天参考、50–274 评价、间隔至少 12 的 5 日压力测试中，有 48.8% 与基准同分，提升概率 28.5%。仅保留基准至少 0.65 的 707 组，平均增量为 −0.01584。条件筛选会产生向均值回归，不能直接拿它预测公榜。25 日整块重抽后，远距增量第 5 百分位为 −0.00275，单看 50–249 为 −0.00534。

选用它做有独立研究价值的探索，是为了在保留 V174 的同时只改变一个因子。验证受行情段落影响大，跨期仍存在失真。详见 [V178 的分组归因](../V178/README.md)。不继续叠加方向系数。

复算需保留 Windows 项目结构和前序冻结记录。audit 只用历史。freeze 与 export 是单次工程步骤，请在干净的输出副本使用，不会提交到平台。

~~~powershell
.\.venv\Scripts\python.exe -B SourceCode/direction_v177.py audit
.\.venv\Scripts\python.exe -B SourceCode/direction_v177.py freeze
.\.venv\Scripts\python.exe -B SourceCode/direction_v177.py export
~~~
