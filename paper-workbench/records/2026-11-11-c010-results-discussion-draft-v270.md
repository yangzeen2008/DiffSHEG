# C-010 结果与讨论 v270 · 暖段左手最大跨度的一阶退化

2026-11-11，本轮触发 UTC 2026-11-11T00:31:49.782Z。接续 [v269 的十响应有限步](2026-11-11-c010-results-discussion-draft-v269.md)。

**暖段左手自由区间最大跨度误差已有明确不利的一阶贡献。** 这项读数是 v269 剩余越门代价中，按各自原门限归一后增幅最大的一项。在原 E9、t = 0.25 基点，沿 v269 实际 FP32 位移的表示梯度投影为 [0.025944786959, 0.025944796251] cm，超过原门限 1.28876023e-05 cm。已存有限误差增量为 0.025691680132 cm。有限增量减投影为 [-0.000253116119, -0.000253106827] cm，来源仍未知。 [投影区间与已存有限对照](../../logs/c010_warm_left_free_max_span_first_order_complete_JSON_20261111_v1/warm_left_free_max_span_scope.json)

14 个自由帧提供 91 对距离。基点唯一最大帧对为第 20 和 33 帧（从 0 编号），比次大帧对长 0.345665362 cm。基点最大跨度 3.140174604 cm，目标 3.169050627 cm，已存端点最大跨度 3.114482924 cm。两端都低于目标。只要两端沿用相同 91 帧对，基点最大帧对在有限端点至少缩短 0.025691680 cm，因为任何单对距离都不超过端点最大值。端点最大帧对身份仍未知。 [帧对与物理资格](../../logs/c010_warm_left_free_max_span_first_order_CPU_20261111_v1/readback/warm_left_free_max_span_physical.json)

原两层基点的 9 项损失和 306 项代价逐值一致，十个既有梯度及虚拟位移双 SHA 精确复现。两次物理差分均保留原最大帧对和欠幅分支，单坐标 AD/FD 差 7.3e-11。区间覆盖表示点积的乘法和归约舍入，物理检查只核验一个坐标。结果适用于该基点、该帧对的局部分支和固定方向，未识别有限余项的成因。 [时间、调用与资源](../../logs/c010_warm_left_free_max_span_first_order_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

v269 保留暖段幅度、对齐和向量 MSE 收益、冷段 D3 保护及 15 项姿态解除越门上升。完整筛查仍有 52 项代价越门升、9 项余弦降，本轮没有新有限状态或动作质量。自然度、语音协调、原 neural 最终 RNG/flags、旧 U2 S 点积、I/AT 负结果、旧 STOP 与 claim 保留。 [收益与退化边界](../../logs/c010_warm_left_free_max_span_first_order_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次。2 原生基点、11 VJP、1 物理 AD、2 FD、4 FK / 6 Torch FK、1 新投影和 1 虚拟位移，0 安装、重测端点、训练或 ODE。总计 20.672s，worker 17.438s，退出与回读 1.297s。准备 139.320s，传输与预检 5.297s 单计。原生双 0、全状态恢复、无残留，30 项 SHA 匹配。

唯一下一步检验原半径能否保留十项既有响应，同时使暖段左手该分支的跨度误差一阶下降半个原基点欠幅。 [下一单元](../../logs/c010_warm_left_free_max_span_first_order_complete_JSON_20261111_v1/next_single_unit.json)
