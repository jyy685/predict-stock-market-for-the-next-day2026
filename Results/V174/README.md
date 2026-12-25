# V174 手册的单变量与连续分数

2026-12-19 北京时间 00:50 上传，00:51 核实 [Complete 0.69244](reported.csv)，比 V172 高 0.03729。当时第 7，与第 6 名同分。公榜约 30%，未改最终选片。

## 假设和做法

按用户提供的《模型与实验手册》末尾单变量独立实现。每个日期独立对涨跌幅 feature013 和换手率 feature011 排名，同值取平均名次。中心秩 R=(名次−0.5)/股票数−0.5。原始 S=corr(R(涨跌幅)²,R(换手率))。对 Train 的 250 个 S 取均值 μ 和样本标准差 σ，预测 z=(μ−S)/σ。V174 以 sigmoid(z/4) 做单调映射，同日股票同分，日内 AUC 为 0.5。映射用于输出合法分数，未经概率校准。

手册原式在 ±4 截断，前期研读已发现验证期 8 天被并成最高分。这里保留原始顺序。只提交连续版，不能用回执推断截断版的线上成绩。按原训练区间做的[四个窗口复算](replay.csv)中，三个历史窗口均未触及截断，均值 0.524896。Validation 由 0.661651 升至 0.680871。项目三折另有 0.532610，日期见 [V176](../V176/rolling.csv)。这个改动利用过验证结果。收益排名反射时 S 不变，方向来自经验关联。

[计划](protocol.md) · [程序](../../SourceCode/manual_v174.py) · [参考统计量](history.csv) · [冻结记录](freeze.json) · [导出核验](manifest.json) · [正式文件](Submission_V174_turnover_rank.csv)

所有版本仅用 Train 拟合，Validation 用于研究和选型，Test 只在锁定后用于当日独立推理和格式核验。不使用隐藏标签、未来测试日期或外部行情。两份提交都逐行核验 57,138 个 ID、顺序、有限概率和重复排序。历史查重只覆盖本地能取得的文件。项目根目录中可用以下命令在干净副本复算。脚本不会在线提交，正式目录中冻结和导出均拒绝覆盖。

~~~powershell
.\.venv\Scripts\python.exe -B SourceCode/manual_v174.py freeze
.\.venv\Scripts\python.exe -B SourceCode/manual_v174.py export
~~~

对应后续的 [V175 分解](../V175/README.md)、[V176 交互检验](../V176/README.md)、[V177 复核](../V177/README.md)。
