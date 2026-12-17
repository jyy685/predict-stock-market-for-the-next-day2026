# V134　候选评分与公私榜划分敏感性

[选日约束](../V129/README.md) · [评分公式](../V130/README.md) · [旧模型复核](../V132/README.md) · [日期归因](../V133/README.md) · [评分命令](../../SourceCode/score_v134.py) · [测试](../../SourceCode/test_score_v134.py)

2026-12-17。仍以已知最佳分为同分参照。新工具增加五种选日机制、不同目标日期数量、三个滚动折的独立表现和 V128 对照。先看跨情景是否翻转，再查 [长跨度结果](../V132/summary.csv) 及最新验证。若短折正而长窗或验证明显为负，不凭短折提升判定有公榜收益。

## 对未来候选使用

复用 V128 输入格式，CSV 只含 origin、date_enc、sample_id、score。由模型生成三个 50 日的历史折外分数。origin 为 100、150、200，各拟合至起点减二，起点当天及其后 49 天独立推理。生成端负责核实时间边界。程序核对历史 ID、行数、有限值与标签配对。无需 Test 文件。先有 V126 缓存，再在项目根目录运行，按实际候选更换路径。

~~~powershell
.\.venv\Scripts\python.exe -B SourceCode/score_v134.py --oof outputs/candidate_oof.csv --reference V122 --save Results/candidate_geometry.csv
~~~

target_days 为 5、13、18，按整日划分或完整样本的三种假设。每折实际抽 4 天再投影，不能替代真实 18 天跨度。delta 为相对参照的未收缩预测，damped_delta 为合并各折模拟分布后缩小的增量，shadow 为参照公榜分加该增量。foldwise_damped 为各折先缩小再平均的对照。old_gap12、old_random18 是 V128 的既有估计。保存时附脚本和输入摘要、时间，不覆盖同名文件。不执行上传。

以 V73 为参考回放 V122，18 日五情景增量 +0.003241，合并收缩后预估 0.646674，实际 0.65173，低估约 0.00506。此前的原 V128 随机18估计 0.64691 更接近。不能将此次回放当作命中。以 [combined.csv](combined.csv) 为现行输出，[replay.csv](replay.csv) 是仅按折收缩的早期对照。

## 按日期切分还是按行切分

[约定](protocol.md) · [模拟程序](../../SourceCode/split_v134.py) · [结果](split.csv)

同一套早期预测和相同 512 组合法 18 日组合。按行在每组中随机选取约 30% 的样本，或取完整 5 日作为模拟公开部分，其余为私有部分。下面是两部分相对 V122 的 AUC 增量符号相反的比例。程序另用 sklearn 检验抽样 AUC。

| 候选 | 按行约三成 | 按整日 5 对 13 |
|---|---:|---:|
| 全日同步 | 3.91% | 53.32% |
| 平滑同步 | 3.12% | 48.63% |
| V121 | 2.73% | 50.39% |
| V125 | 3.91% | 34.77% |

同一批合法日期的日期构成差异足以改变两榜一致性。以上是模拟条件下的敏感性，不能用来断定比赛采用哪种划分。未查私榜，也未用真实公榜成绩调权。

~~~powershell
.\.venv\Scripts\python.exe -B SourceCode/split_v134.py
.\.venv\Scripts\python.exe -B SourceCode/test_score_v134.py -v
.\.venv\Scripts\python.exe -B SourceCode/score_v134.py --reference V73 --replay V122
~~~

测试覆盖组合数、权重递推、压力特征不含未来标签、日期矩阵与抽样对照、相同候选零差以及旧结果核验。
