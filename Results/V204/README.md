# V204　合并日均分和涨跌幅独特率

[脚本](../../SourceCode/combine_v205.py) · [主结果](summary.csv) · [各窗](windows.csv)

V200 simple 的分子中再加 Q/2，Q 为 V201 的 H 与 V203 整数分组 A 分别做历史双倍中心分位后取平均。add_blend 三折 +0.007344，验证 +0.005915。add_high 只用 H，三折更高，验证更弱。add_bin20 只用 A，验证较好。三种均为本地历史方案。V204 add_blend 为 V205 的低风险对照。
