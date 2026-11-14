# C-010 结果与讨论 v277 · 跨前缀 D3 修复的一阶可行性

2026-11-11，本轮触发 UTC 2026-11-11T01:17:20.559Z。接续 [v276 的跨前缀与段内 D3 对照](2026-11-11-c010-results-discussion-draft-v276.md)。

**原半径内可同时保留十三项既有响应，并让暖段左手跨前缀 D3 向量残差 RMS 一阶下降 1.648422 m/s³。** 在原 E9、t = 0.25 基点，第十四项目标等于 v275 已存跨前缀增量的一半，方向相反。联合最小平方范数占原半径平方的比例为 [0.321045007870, 0.321079572562]，所需最小步长约为原半径的 56.66%。第十四项新增的平方范数比例为 [0.0118361972, 0.0118460224]。 [十四梯度 Gram 与区间证书](../../logs/c010_warm_left_D3_crossing_Gram_complete_JSON_20261111_v1/warm_left_D3_crossing_Gram_scope.json)

原两层的 9 项损失和 306 项读数逐值一致，十四个表示梯度 SHA 复现。跨前缀项沿用同一固定前缀和差分起点 17、18、19，以及 v276 的物理坐标资格。复用 91 个既有内积，新增 14 个。两种区间均证得正定，结论覆盖该基点、表示梯度和冻结的十四项一阶响应。 [跨前缀支持与资格](../../logs/c010_warm_left_D3_crossing_Gram_CPU_20261111_v1/readback/warm_left_D3_crossing_role.json)

原段内 D3 幅度和对齐目标仍在十三项响应中。把原基点的预测 RMS、目标 RMS、余弦及向量残差 RMS 代入链式法则，得到段内 D3 残差 RMS 的解析参考 -7.612105816 m/s³。该数值来自冻结目标和已存标量，实际 FP32 投影和有限步仍待测量。 [段内解析参考](../../logs/c010_warm_left_D3_crossing_Gram_CPU_20261111_v1/readback/warm_left_D3_internal_analytic_reference.json)

v275 的暖段幅度、姿态和冷段保护仍有局部有限证据，完整筛查保留 44 项代价越门上升和 10 项余弦下降。本轮没有新增有限动作证据。自然度、语音协调、原 neural 最终 RNG/flags、旧 U2 S 点积、I/AT 负结果和旧 STOP、claim 保留。 [收益、退化和未知](../../logs/c010_warm_left_D3_crossing_Gram_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次。2 原生基点、14 VJP、4 FK / 4 Torch FK、14 新内积及 91 旧内积。0 物理 AD/FD 重放、方向构造、安装、有限端点或训练。总计 23.110s，worker 19.610s，退出与回读 1.329s。准备 119.548s，传输和预检 5.407s 单计。原生双 0、全状态恢复、无残留，30 项 SHA 匹配。 [时间、调用和资源](../../logs/c010_warm_left_D3_crossing_Gram_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步做一次十四响应最小剂量有限步。检验跨前缀残差能否比原基点下降至少 0.824211 m/s³，段内能否保留至少一半既有有限收益，并核对所有既有局部目标和完整代价。 [下一单元](../../logs/c010_warm_left_D3_crossing_Gram_complete_JSON_20261111_v1/next_single_unit.json)
