# V32　历史推理和复核输入

本轮只复核了 Train 日期，主提案仍未通过初筛。以下给出历史模型和独立的单日接口，便于在原样本上复算。[实现](../../SourceCode/inference_v32.py)不会主动打开验证或测试面板。

## 单日接口

在项目根目录运行 Python，把 SourceCode 加入导入路径。一个交易日只提供原始面板的十列。date_enc、Stk_enc、sample_id 用于同日检查、排序和对齐，七个可见字段为 feature001、feature002、feature003、feature011、feature013、feature014、up_lag0。保留 Parquet 原有浮点精度，流动性列的样本标准差需复现原实现。不要传入标签。当天 V21 输入必须是单调概率映射前的逐行原始分，索引为 sample_id，列名 V21。整日均值或概率列都不能替代逐行原始分。

以下示例恢复截至 98 日的已封存参数，对第 100 日做一次单日复核。读取单个 50 日历史缓存后，只把对应当天的向量传给模型。缓存按日期和 Stk_enc 排序，脚本先校验原始样本键。对其他封存起点，可直接从同名历史缓存按样本键构造 baseline。

```python
import sys
sys.path.insert(0, "SourceCode")
import numpy as np
import pandas as pd
import amplitude_v32 as a
from inference_v32 import restore, predict_snapshot

model = restore(100)
fields = a.KEYS + a.RAW
raw = pd.read_parquet("Train.parquet", columns=fields,
                      filters=[("date_enc", "==", 100)], use_threads=False)
raw = raw.sort_values("Stk_enc").reset_index(drop=True)
prior = pd.read_parquet("outputs/v10/baseline_100.parquet", columns=["sample_id"],
                        filters=[("date_enc", "==", 100)], use_threads=False)
np.testing.assert_array_equal(prior.sample_id, raw.sample_id)
with np.load("outputs/v21/100.npz") as f:
    values = f["V21"][f["date"] == 100]
baseline = pd.Series(values, index=raw.sample_id, name="V21")
adjusted = predict_snapshot(model, raw, baseline)
print((adjusted - baseline).mean())
```

返回的 Series 名为 V32，按 raw 行顺序保留 sample_id。predict_snapshot 按样本键校验基准，允许调用方的基准与输入行序不同。接口拒绝额外标签、重复键、不同日期混合、缺失原始分和预测日早于模型起点的情况。若希望只取日度位移，可用 `model.predict(inference_v32.features(raw))[["shift"]]`，其中 inference_v32 需先导入。

## 参数与日期边界

- `restore(origin)` 只还原已封存的 75、100、125、150、175、200、225 七个起点。冻结窗复用 100。先核对训练记录哈希，再从 weights.csv、diagnostics.csv 恢复系数，从旧特征表取得截至起点减二的原精度三项参考分布。系数文件保存十位小数。八个训练窗口的首末日共 16 次乱序复核中，同日位移和封存值的最大差为 2.1×10⁻¹⁰。
- 需要完全一致的结构诊断时直接取 [daily.csv](daily.csv) 对应 period 和 date_enc 的 shift，与相同窗口的 V21 逐行原始分相加。不要把滚动和冻结中同一日期的分数混用。
- 后续如另行授权复核起点 250，训练端使用 `data, rate, keys = a.history("Train")`，再用 `a.fit_prefix(250, data.loc[:248, a.INPUT], rate.loc[:248])`。推理端仍为上述单日接口，使用起点 250 的 V21 同一批样本。单独复核 18 日组合时，两个模型均应按起点 50 固定到 48 日。当前未执行这两项复核。
- 本轮没有测试集导出流程。主分和对照在 [protocol.md](protocol.md) 已固定，不能根据后续复核结果增删控制项、改变方向或重选位移系数。
