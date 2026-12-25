# 股票次日涨跌预测

2026-12-20 仅本地更新至 [V219](Results/V219/README.md)。已复算 84 列字典，保留原有个股排序。[V216](Results/V216/README.md) 作为日度修正候选。公榜记录仍为 V194 0.70292，本轮未提交。

2026-12-19 仅本地更新至 [V207](Results/V207/README.md)。公榜记录仍为 [V194 0.70292](Results/V194/reported.csv)。本地优先 [V205 连续版](Results/V205/README.md)，保留 V204 对照，未提交。

## 截至 V196 · 2026-12-19 15:29

**[V194 公榜 0.70292](Results/V194/README.md)**，比 V188 高 0.00742，第 6。今日机会已用完。[正式文件](Results/V194/Submission_V194_asymmetric_stock.csv) · [研究复盘](Results/V196/README.md) · [31 条成绩](Results/public_scores.csv)

南京大学《社会经济网络》期末项目。使用截至预测日收盘可见的个股和经济网络信息，预测下一市场交易日上涨的概率。比赛使用整体 ROC-AUC，实验同时报告日均 AUC，用于检查同日个股排序。

## 截至 V190 · 2026-12-19 下午

**[V188 公榜 0.69550](Results/V188/reported.csv)**，第 6 名。V174 决定日期先后，V19 区分同日个股。[正式文件](Results/V188/Submission_V188_market_stock_order.csv) · [工作记录和下一步](Results/V190/README.md) · [30 条回执台账](Results/public_scores.csv)

## V179–186 历史研究 · 2026-12-19

[跨期偏移与极端方向](Results/V186/README.md) · [诊断图](Results/V186/diagnostics.png)。保留 V174 基准，未提交。

## 截至 V178 的结果 · 2026-12-19

**[V174](Results/V174/README.md) 公榜 0.69244**，较 V172 提高 0.03729。保留手册单变量的连续排序。另一个方向交互方案 [V177](Results/V177/README.md) 为 0.66547。[研究结论与接续](Results/V178/README.md) · [成绩台账](Results/public_scores.csv) · [V174 文件](Results/V174/Submission_V174_turnover_rank.csv)

## 截至 V173 的结果 · 2026-12-19

**[V172](Results/V172/README.md) 公榜 0.65515**，相对 V122 提高 0.00342。保留个股顺序，只在分歧日叠加三个条件交易信号。[回执](Results/V172/reported.csv) · [预测文件](Results/V172/Submission_V172_mirror_residual.csv) · [完整成绩](Results/public_scores.csv) · [V173 剩余候选审查](Results/V173/README.md)。

## V163 阶段记录 · 2026-12-17

**公榜最高 [V122 同行同步差](Results/V122/README.md) 为 0.65173**，比 V73 高 0.00529。最近一次 [V162 纯市场模型](Results/V162/README.md) 为 0.54272。V163 复核了这次落差，没有新增提交。

[结果总览](Results/README.md) · [逐版研究索引](Results/versions.md) · [公榜记录](Results/public_scores.csv) · [V122 提交文件](Results/V122/Submission_V122_tail_sync.csv) · [V163 复盘](Results/V163/README.md) · [接续说明](实验记录与接续说明.md)

| 关注点 | 阅读入口 |
|---|---|
| 哪个方案在线上表现最好 | [V121 与 V122 的共同冻结记录](Results/V121/freeze.json)和[V122 归因](Results/V124/README.md) |
| 本地估分为什么会失准 | [历史回放](Results/V126/README.md)、[选日敏感性](Results/V134/README.md)和[阶段偏移](Results/V163/README.md) |
| 单一统计量能否代替个股模型 | [成交离散度](Results/V142/README.md)、[重复值与分位](Results/V155/README.md)和[状态切换](Results/V160/README.md) |

以下按研究阶段保留当时的判断。分数、名次、待提交计划和剩余额度只对应记录当天。

## V22–V26 市场方向与跨日排序（2026-12-15）

保留 [V21](Results/V21/README.md) 为正式基准，**公榜 0.64605**。新增五条市场研究路径都没有在时间窗口和不同抽样方式下稳定改进。未生成这五个版本的提交文件。

| 研究问题 | 实验结果 |
|---|---|
| [V22 量价能否确认趋势](Results/V22/README.md) | 价量信号不一致时，官方验证的 13 天中仍有 9 天延续，直接反转会损失分数 |
| [V23 行业与分析师网络](Results/V23/README.md) | 只按每日均分评估会误判增量的正负。应在逐股预测上比较同一批跨日样本对 |
| [V24 用日期对损失拟合市场](Results/V24/README.md) | 远距离配对有所改善，平移窗口和验证未复现 |
| [V25 标准化与流动性](Results/V25/README.md) | 标准差在部分日期主要取决于样本数。换成网格分位距后滚动提高，验证下降 |
| [V26 五日隐状态](Results/V26/README.md) | 通过上涨比例和涨跌相关性判断延续或反转，三折整体均下降 |

## V21 价格估计与共动网络（2026-12-15）

[正式提交](Results/V21/Submission_V21_price_network.csv)公榜 **0.64605**，比 V12 高 0.00041，较 V8-B 高 0.00265。提交页与榜单均已核验，排名第 11。训练只使用 Train。后续实验以 V21 为参照。

从同日量价比和重复取值推算开盘跳空、日内变化和最小价格格数，训练强弱市两组个股排序模型，再用历史共动网络修正顺序。保持 V8-B 每日原始均分和标准差。相对 V12，滚动整体 AUC 提高 0.00059，日均提高 0.00735，150 天里有 93 天日内排序改善。固定间隔、冻结及官方验证整体也提高。

[结果、图表和复算](Results/V21/README.md) · [V13–V21 的路线记录](实验记录与接续说明.md) · [事前估分](Results/V21/pre_submission_20261215.csv) · [回报](Results/V21/reported.csv) · [额度](Results/提交策略.md)

用仓库归档和题目文件直接复算本次提交，运行 `python -B SourceCode/export_v21.py`。默认只在本地核验，不会向 Kaggle 发送内容。下文按时间保留旧版的阶段判断。

## V12 条件选股（2026-12-15）

[正式提交](Results/V12/Submission_V12_market_experts.csv)公榜 **0.64564**，比 V8-B 高 0.00224。V12 保留 V8-B 每天的原始均分和标准差，用市场均分混合两组个股模型，150 个滚动回测日中有 101 天的日内排序改善。V13–V21 的主对照为 V12。

[结果、复算与风险](Results/V12/README.md) · [成绩记录](Results/V12/reported.csv) · [每日提交安排](Results/提交策略.md)

## 组员从这里开始（2026-12-15）

阅读[研究思路与实验交接](研究思路与实验交接.md)。A1、B3 已初筛，B1、C1、C2 的结果见上方 V12。文末附 V8-B 分解复算代码和结果回填模板。下列条目按实验日期保留当时判断。

## V10 市值稳健版已评分（2026-12-15）

用户回报 `Submission_V10_size_safe.csv` 得分 **0.63107**，低于 V8-B 的 **0.64340** 共 0.01233。首轮前向估分未命中，暂停按原顺序提交同类候选。V8-B 继续作为线上基准。[冻结预测与回报对照](Results/V11/README.md) · [实际成绩](Results/V11/reported.csv) · [排名变动核验](experiments/size_safe_review.json)

## V11 提交前估分与历史回放（2026-12-14）

估分实验复现 8 个已评分模型和 3 个 V10，另加入两个 V11 对照。状态匹配加收缩在保留 18 日的检验中降低平均绝对误差 7.34%，但在保留 12 日间隔时略差，暂不启用。简单稀疏分差法在 7 次历史提交回放中平均误差 0.00476，尚未通过时间外双重检验。

[估分实验与复现](Results/V11/README.md) · [正式对照记录](Results/V11/pre_submission_20261214.csv) · [稀疏分差预测](Results/V11/shadow_20261214.csv) · [收到成绩后核对](SourceCode/score_ledger.py)

## V10 市值分组与日内价格区间（2026-12-14）

用户回报 V9 得分 **0.63911**，保留 V8-B 的 **0.64340** 为线上基准。V10 对 8 个已评分版本做了同口径复盘，比较 40 个日度修正方案。优先候选 `size_safe` 把涨跌幅和换手率的离散度分市值组计算，再限制单日修正幅度。连续滚动 0.56252，12 日稀疏 0.58537，官方验证 0.75403。V10 尚未提交。

[实验与复现](Results/V10/README.md) · [首选预测](Results/V10/Submission_V10_size_safe.csv) · [线上与本地对照](Results/V10/scored_models.csv) · [本地估分设想](Results/V10/score_hypotheses.md)

## V8 单模型联合排序与组合（2026-12-14）

**V8-B 已取得 Kaggle 0.64340**，由用户回报。它比之前的 Train-only 最佳成绩 V5 激进版 0.64117 提高 0.00223，距 0.65 还差 0.00660。用户随后回报 V8-A 为 **0.62053**，低于 V8-B 0.02287。保留 V8-B 为已评分基准。

本轮比较 22 个新方案、5 个组合及 3 个历史对照。V8-A 直接为每行预测一个排序分数，连续滚动 0.56180，稀疏 0.56452。V8-B 按涨跌延续性在 V6-C 中引入 V8-A，连续滚动 0.55872，稀疏 0.58313，官方验证 0.75542。四组抽样种子均通过原有八项筛选。18 日模拟中平均领先 V5 激进版 0.00080。

[V8-B 组合版](Results/V8/blend/Submission.csv) · [V8-A 独立版](Results/V8/Submission.csv) · [回测、消融与复现说明](Results/V8/README.md) · [18 日模拟](Results/V8/blend_stress.csv)

## V9 行业宽度与收盘集中度（2026-12-14）

以已评分 V8-B 为基准，新增六种行业修正和一组市值匹配置换对照。V9 行业版在 18 日模拟中平均提高 0.00153，间隔 12 日的滚动回测降低 0.00263，线上降低 0.00429。V8-A 评分后补做了[历史失分幅度分组检验](Results/V9/after_v8a.csv)。

[V9 候选](Results/V9/Submission_V9_industry_joint.csv) · [两次提交的选择与模拟局限](Results/V9/README.md) · [配对结果](Results/V9/paired_18.csv)

## V6-C 双重确认（2026-12-14）

V7-A 线上回报为 0.61487。后续固定 V5 激进版的个股排名，用个股延续性和市场整体方向共同调整跨日分数。V6-C 连续滚动为 0.55838，12 日稀疏为 0.58316，官方验证整体为 0.75330。V5 激进版以 0.64117 保持已评分的 Train-only 基准。

[V6-C 预测文件](Results/V6-C/Submission.csv) · [实验报告及复现](Results/V6-C/README.md) · [17 组对照](Results/V6-C/metrics.csv)

## V6 市场状态、网络扩散与 V7 分布检索（2026-12-14）

本轮在 `experiment/regime-diffusion-v6-v7` 分支比较 52 组模型与对照。V6-A 在三个连续滚动窗口均超过 V5 激进版，间隔 12 日的滚动 AUC 为 0.58398，官方整体为 0.74331。它与 V5 激进版的滚动分差主要来自第二折，未通过整套替换条件。现有 Train-only 线上基准仍为 V5 激进版的 **0.64117**。

[实验报告与复现说明](Results/V6/README.md) · [52 组指标](Results/V6/metrics.csv) · [分状态回测](Results/V6/states.csv) · [V6-A 预测](Results/V6/V6-A/Submission.csv) · [V6-B 预测](Results/V6/V6-B/Submission.csv) · [V7-A 预测](Results/V6/V7-A/Submission.csv)

在仓库根目录运行 `python -B SourceCode/regime_v6.py --stage predict` 复现三个候选，运行 `python -B SourceCode/test_regime_v6.py` 复核。重训与评估使用 `--stage all`。

## V5 实验分支（2026-12-14）

[V5 稳健版](Results/V5/Submission.csv) 的三折滚动 AUC 从 V4 的 0.54801 升至 0.56053，间隔 12 日的稀疏滚动从 0.57157 升至 0.58338，官方验证整体从 0.69212 升至 0.69814。末折和官方验证期的稀疏抽样有回落。分享聊天回报 V5 稳健版 Kaggle 得分 0.63761，激进版 0.64117。

[查看实验报告与复现说明](Results/V5/README.md) · [55 组对照](Results/V5/metrics.csv) · [模型与权重](Model/V5)

按下文准备 Git LFS 和 Python 依赖后，运行 `python -B SourceCode/market_v5.py --stage predict` 从保存的权重复现 V5。重训全部实验时需安装 PyTorch，运行 `python -B SourceCode/market_v5.py --stage all`。

## 工作约定

1. **动手前先看远端试验记录**：`git fetch` 后先读 [模型诊断与改进记录.md](模型诊断与改进记录.md) 各节结论，以及 `experiments/*.json` 里已有的结果，避免重复做已被否定的实验（目前已否定的方向见诊断文档第八至十、十四节）。
2. **每轮实验后提交记录**：脚本、结果 JSON、诊断文档新增小节，三样必须一起入库并推送。
3. **线上分数必须回填**：每次 Kaggle 提交的分数写进诊断文档的对照表，作为判断本地标尺是否可靠的外部依据。

| 路径 | 内容 |
| --- | --- |
| `SourceCode/` | 网络特征构建、核心模型训练和提交文件生成 |
| `Features/` | 已构建的股票网络特征与日度特征表 |
| `Model/`、`Results/` | 已保存的模型、配置和消融结果 |
| `experiments/` | 训练窗口、市场分散度、历史量价、成对排序、TabM 对照及双塔/诊断实验 |
| `Train.parquet`、`Validation.parquet`、`Test.parquet`、`Relation.parquet` | 课程面板和关系数据 |
| `Feature_dictionary.csv`、`Kline_history.npz` | 特征字典和匿名 K 线窗口库 |
| `Submission_sample.csv`、`Submission.csv` | 官方格式模板和当前项目预测 |
| `实验记录与接续说明.md` | 实验记录、回测口径、Kaggle 提交记录与接续建议（含 12 月 8 日冲榜日志） |

## 双塔模型（第二轮改进）

对数据生成机制与评测指标的关键诊断见 [模型诊断与改进记录.md](模型诊断与改进记录.md)，核心结论：

1. 342 个特征按日做了截面标准化。仅凭标准化值无法确定原始均值和尺度。`up_lag0..4` 保留了涨跌标记，分布形状及其与标记的关系是否提供额外方向信息仍需检验。
2. 官方验证集整体 ROC-AUC 的正负股票对中，97.72% 跨日。市场分数和个股分差都会影响这些配对，详见[分数分解](研究思路与实验交接.md)。
3. Test 相邻采样日至少间隔 12 个交易日。按面板行号做 shift 或 rolling 时，不能将相邻测试日期当作连续交易日。

据此实现 [SourceCode/two_tower.py](SourceCode/two_tower.py)：

- **日度塔**：`disp3` 截面离散度（`chg_iqr, turn_iqr, liq_sd`）+ 体制门控的市场宽度。门控用「相邻标签滞后列的截面相关」这一每天都可算、Test 日也算得出的**体制探针**，自动在「宽度反转」与「宽度持续」之间换向。
- **日内塔**：浅层 LightGBM lambdarank（15 叶/深度 4/120 轮）。
- **β 选择**：脚本内置四条门槛（滚动均值/最差折 Pooled、验证 Pooled/Daily 均优于首版），在满足者中取滚动 Pooled 最大。

复现（一条命令即可写出合规 `Submission.csv`、`Results/two_tower.json` 与模型）：

```powershell
.\.venv\Scripts\python SourceCode\two_tower.py
```

| 模型 | 滚动 B/C/D | 滚动均值 | 滚动最差折 | 验证 Pooled | 验证 Daily | Kaggle 分数 |
| --- | --- | --- | --- | --- | --- | --- |
| 首版 `lgbm_stock_only_mkt` | 0.5264/0.5515/0.5526 | 0.5435 | 0.5264 | 0.5497 | 0.5035 | 0.59740 |
| 双塔（β=0.25，自动选中） | 0.5537/0.5486/0.5480 | **0.5501** | **0.5480** | **0.7495** | **0.5063** | **0.63408** |

实测结论：双塔相对首版线上 **+0.0367（+6.1%）**。把 0.63408 按跨日/日内分解可得 `AUC_跨日 ≈ 0.642`，与「赛期目标离散度中等」的预判一致（预测区间 0.55–0.72，中枢 0.62–0.66）。

首版提交已备份为 `Submission_round1_baseline.csv`。

> **关于稳健性**：组合式 purged CV（10 块取 2，45 个切分，1 日 embargo）显示单个「折」的 Pooled AUC 标准差约 0.027、95% 区间约 [0.478, 0.572]，因此上表中 0.01 量级的差异应视为噪声。门控在 Train 类体制下与纯离散度打平，其增量只出现在市场宽度持续性为正的体制里。详见 [模型诊断与改进记录.md](模型诊断与改进记录.md) 第八节。

## K 线形态检索模块

课程要求项，独立于预测管线：[SourceCode/kline_retrieval.py](SourceCode/kline_retrieval.py) 在 20 万个匿名 10 日窗口上实现欧氏距离粗筛（全部窗口）+ 多变量 DTW 精排（Sakoe-Chiba 带宽 2，按路径长度归一），排除自身后输出 Top-K 邻居与对比图。

```powershell
.\.venv\Scripts\python SourceCode/kline_retrieval.py
```

产物：`Results/kline_retrieval.json`（邻居索引与两种距离）、`Results/kline_retrieval.png`（查询 vs Top-3 六通道对比）。

库虽带有 `channel_names`（return / opening_gap / body / upper_shadow / lower_shadow / amplitude）与 5 档分位编码，但没有股票 ID、日期与次日标签，**因此不报告任何「近邻上涨比例」**。把面板股票日反查回库的定量结论见诊断文档第十节：语义可对齐，但每个股票日平均对应约 37 个候选窗口，无法唯一定位。

## 复现

克隆后运行 `git lfs pull` 取回 Parquet 文件。主流程使用 Python 3.13。下面的依赖版本与本地项目环境一致。

```powershell
git lfs pull
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy==2.2.5 pandas==2.2.3 pyarrow==26.0.1 scipy==1.15.3 scikit-learn==1.6.1 lightgbm==4.7.0 xgboost==3.4.1 joblib==1.5.1
.\.venv\Scripts\python audit_panels.py
.\.venv\Scripts\python SourceCode/train_and_submit.py --out outputs/reproduced
```

重建网络缓存时运行 `python SourceCode/build_network_features.py`；重建日度特征缓存时运行 `python SourceCode/day_features.py`（生成 `Features/day_table.parquet`，供 `experiments/` 中部分脚本使用，未纳入版本库）。补充实验的输入、额外依赖和命令见 `experiments/` 中各脚本顶部说明。部分补充实验需要早期因子或行业实验的中间表；同目录保留了这些对照的已计算结果。

[Kaggle 赛题与数据说明](https://www.kaggle.com/competitions/predict-stock-market-for-the-next-day2026/overview)
