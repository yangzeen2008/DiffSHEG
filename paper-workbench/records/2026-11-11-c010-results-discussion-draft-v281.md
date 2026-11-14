# C-010 结果与讨论 v281 · 双手跨前缀 D3 的原半径可行性

2026-11-11，本轮触发 UTC 2026-11-11T01:48:21.085Z。接续 [v280 暖右归因](2026-11-11-c010-results-discussion-draft-v280.md)。同一 E9、t=.25 与两种前缀下，固定 v277 全部十四项一阶目标。暖左跨前缀残差目标 -1.648421775 m/s³。暖右目标 -0.223354917 m/s³，取自 v275 已验证实际位移的右侧投影 Decimal 区间中点。两侧仍使用起点 17、18、19。 [目标、梯度与支撑](../../logs/c010_warm_bilateral_D3_crossing_Gram_complete_JSON_20261111_v1/bilateral_D3_crossing_Gram_scope.json)

**十五项响应在原 G-private L2 半径内同时可行。** 最小步长平方除以原半径平方的 Float 外包区间约 [0.3212187484, 0.3212541244]，对应原半径的约 56.67616% 至 56.67928%。新增右行的条件主元约 [0.832741318, 0.832786621]，整个区间为正。追加的归一化平方步长约 [0.0001737405, 0.0001745519]。原十四项主元及贡献逐项一致。复用 105 项 Gram，仅计算新增右行的 15 项。 [两条数值通道及全部 Gram](../../logs/c010_warm_bilateral_D3_crossing_Gram_CPU_20261111_v1/readback/warm_bilateral_D3_crossing_full_radius_Gram.json)

暖左段内残差的一阶解析参考仍为 -7.612106 m/s³，来自原幅度和对齐响应。可行性限于这组固定输入的表示梯度与原半径。实际 FP32 位移能否兑现双侧有限收益仍未知。v278 完整筛查保留 49 项代价越门上升及 11 项余弦下降。自然度、语音协调、原 neural 最终 RNG/flags 和旧 U2 S 点积仍未知。

研究及退出回读 24.094 s，工作进程 20.687 s，准备 140.154 s，传输预检 5.671 s。未构造位移或安装临时参数，未新增有限端点。原生双 0、31 份 SHA，既有 STOP 和 claim 保留。 [全部调用和资源代价](../../logs/c010_warm_bilateral_D3_crossing_Gram_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步做一次十五响应最小步长有限检验。保留 v278 全部局部门限，并要求暖右跨前缀 D3 残差相对原基点至少下降 0.111374 m/s³，同时核对完整代价。 [下一单元](../../logs/c010_warm_bilateral_D3_crossing_Gram_complete_JSON_20261111_v1/next_single_unit.json)
