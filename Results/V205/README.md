# V205　连续增强第二个市场判断

**历史优先项 double_blend**。令 m 为 V122 校准前的日均原分，M=tanh(m)。沿用 [V204](../V204/README.md) 公式，将 M 换为 tanh(2m)=2M/(1+M²)。这样在接近 0 时响应增强，较大时仍有界。double 省去 Q。sign_blend 换为 sign(m)，靠近零时有跳变。详见 [V207](../V207/README.md)。

[程序](../../SourceCode/combine_v205.py) · [整体比较](summary.csv) · [各窗](windows.csv) · [按日抽样](stress.csv) · [分段复核](blocks.csv) · [对比简式](pairwise.csv)

在早期固定模型下，50–249 相隔至少 12 日，double_blend 对 V194 提高 0.005497。AUC 的同一反向极端配对子集改善 0.026736，相对 V188 净改善约 0.01281。普通日 +0.001208、仅一端极端 +0.014112、近分分歧 +0.022251，这些子组有重叠。验证反向极端改善 0.018001。未使用测试数据。
