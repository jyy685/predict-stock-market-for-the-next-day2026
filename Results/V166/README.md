# V166　持续与反转股票的交易差异

2026-12-19 · [约定](protocol.md) · [整轮结论与复算](../V172/README.md) · [程序](../../SourceCode/compare_v166.py)

沿用 [V165](../V165/README.md) 有效样本，按今天上涨与未涨分两组，再用昨日或此前四天多数上涨与否区分持续和反转。各组计算换手、流动性和振幅差异，并比较幅度与规模相似的股票，附加观察转移概率。过去四日各半的股票只在多数方向计算时排除。

[74 列训练表](train_screen.csv)先按最早 49 日锁定 [18 列](lock.csv)，三折最强为 lag.plain.sum.mean 取负，AUC 0.53050，验证 0.4320，18 日五情景相对 V122 平均 −0.1065。方向出现翻转。未提交，进入 [V167](../V167/README.md) 作为组合的一项。训练特征用 [imbalance_v165.py](../../SourceCode/imbalance_v165.py) 同步生成，再执行下方验证和[对照](review.csv)。

在项目根目录、已有历史缓存的副本中按 V172 顺序运行。

~~~powershell
.\.venv\Scripts\python.exe -B SourceCode/compare_v166.py
~~~
