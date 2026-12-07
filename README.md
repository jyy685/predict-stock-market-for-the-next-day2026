# 股票次日涨跌预测

南京大学《社会经济网络》期末项目。使用截至预测日收盘可见的个股和经济网络信息，预测下一市场交易日上涨的概率。比赛使用整体 ROC-AUC，实验同时报告日均 AUC，用于检查同日个股排序。

| 路径 | 内容 |
| --- | --- |
| `SourceCode/` | 网络特征构建、核心模型训练和提交文件生成 |
| `Features/` | 已构建的股票网络特征 |
| `Model/`、`Results/` | 已保存的模型、配置和消融结果 |
| `experiments/` | 训练窗口、市场分散度、历史量价、成对排序和 TabM 对照实验 |
| `Train.parquet`、`Validation.parquet`、`Test.parquet`、`Relation.parquet` | 课程面板和关系数据 |
| `Feature_dictionary.csv`、`Kline_history.npz` | 特征字典和匿名 K 线窗口库 |
| `Submission_sample.csv`、`Submission.csv` | 官方格式模板和当前项目预测 |

## 复现

克隆后运行 `git lfs pull` 取回 Parquet 文件。主流程使用 Python 3.13。下面的依赖版本与本地项目环境一致。

```powershell
git lfs pull
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy==2.2.5 pandas==2.2.3 pyarrow==26.0.1 scipy==1.15.3 scikit-learn==1.6.1 lightgbm==4.7.0 xgboost==3.4.1 joblib==1.5.1
.\.venv\Scripts\python audit_panels.py
.\.venv\Scripts\python SourceCode/train_and_submit.py --out outputs/reproduced
```

重建网络缓存时运行 `python SourceCode/build_network_features.py`。补充实验的输入、额外依赖和命令见 `experiments/` 中各脚本顶部说明。部分补充实验需要早期因子或行业实验的中间表；同目录保留了这些对照的已计算结果。

[Kaggle 赛题与数据说明](https://www.kaggle.com/competitions/predict-stock-market-for-the-next-day2026/overview)
