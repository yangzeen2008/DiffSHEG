# C-010 结果与讨论 v265 · 暖段双阶目标与冷段右手 D3 的一阶保护

2026-11-11，本轮触发 UTC 2026-11-10T23:55:19.250Z。接续 [v264 的冷段右手 D3 归因](2026-11-11-c010-results-discussion-draft-v264.md)。

**原完整半径可以同时容纳九项固定的一阶响应。** 在原 E9、t = 0.25 基点，保留暖左 D2/D3 两项预测 RMS 下降与两项对齐损失下降，保持 ACC、SHAPE、WARM_ACC、CW 的四个零响应，并把冷段右手自由区间的 D3 向量残差 RMS 导数约束为零。原半径为 0.00207367260241667。最小平方范数相对原半径平方的区间为 [0.296219596065, 0.296231190525]，所需范数约为原半径的 54.43%。固定 LDL 顺序下，第九个约束增加的归一化最小平方范数为 [1.902702e-06, 1.9300094e-06]，严格为正。 [九梯度 Gram 与区间证书](../../logs/c010_cold_right_D3_protected_Gram_complete_JSON_20261111_v1/cold_right_D3_protected_Gram_scope.json)

两原生基线与原 9 项损失和 306 项代价逐值一致，九个表示梯度 SHA 匹配。复用 v260 的 36 个上三角内积，只新增冷右梯度的八个交叉点积和一个自点积。两个来源区间下九个 LDL 主元均为正，外区间严格低于 1。固定响应的可行性只适用于这九个已表示 G-private 梯度和这个基点。实际 FP32 存储、有限动作和完整质量代价待测。 [源与读数边界](../../logs/c010_cold_right_D3_protected_Gram_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

v262 原下降臂暖左幅度、对齐和向量 MSE 局部改善，完整筛查仍有 69 项代价越门升、11 项余弦降。v256 的 75 项代价越门升和 9 项余弦降也保留。自然度、语音协调、原 neural 最终 RNG/flags、旧 U2 独立 S 点积及旧 STOP 沿用原记录。本轮无新动作质量读数。 [完整质量账本](../../logs/c010_cold_right_D3_protected_Gram_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次，2 原生基线分层、9 G-private VJP、4 FK / 4 Torch FK、9 新内积证书、36 旧内积及 3 个有理 LDL 夹具，0 物理 AD/FD、方向构造、安装和训练。研究至回读 18.125s，worker 15.156s，退出与回读 1.281s。准备 141.998s，传输与预检 4.500s 单计。原生双 0、全状态恢复、无残留，25 项 SHA 匹配。 [时间、调用与资源](../../logs/c010_cold_right_D3_protected_Gram_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步用一个新增的受保护最小剂量下降步检验有限迁移。先冻结实际 FP32 投影门限，再和原基线及已存无保护下降臂比较，保留全部 306 项代价与 30 项余弦。 [下一单元](../../logs/c010_cold_right_D3_protected_Gram_complete_JSON_20261111_v1/next_single_unit.json)
