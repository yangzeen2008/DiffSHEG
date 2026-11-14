# C-010 结果与讨论 v267 · 受保护步的 29 项姿态退化

2026-11-11，本轮触发 UTC 2026-11-11T00:11:49.478Z。接续 [v266 的冷段 D3 有限保护](2026-11-11-c010-results-discussion-draft-v266.md)。

**预定的 29 项姿态代价，其一阶投影下界全部超过各自原门限。** 冷段无前缀 16/16，暖段 GT20 自由帧 13/13，超过预定的 15 项判据。这些原 v263 正负步方向翻转的姿态项在 v266 仍越门上升。它们在原 E9、t = 0.25 基点沿同一个实际受保护位移已有不利的一阶贡献。 [逐项投影、有限变化与余项](../../logs/c010_persistent_29_pose_first_order_CPU_20261111_v1/readback/pose_projection_rows.json)

固定两分层的 9 项损失和 306 项代价匹配原基点，九个表示梯度 SHA 和 v266 虚拟 FP32 位移双 SHA 精确复现。姿态按原自由帧局部关节 SO(3) 测地角 RMS（rad）定义。全部 29 项标量和旋转分支过门。每层预选一个关节做最大绝对值物理坐标核验，分别为 no_prefix/pose/4（帧 30，轴 0，差 1.58e-12）、GT20_std002/pose/1（帧 32，轴 0，差 6.45e-12）。这些有限差分只核验两个物理坐标。投影区间覆盖表示梯度与位移的乘法和归约舍入；跨分层窗口有重叠。本轮未测新的有限响应或因果份额。 [物理资格与原位移](../../logs/c010_persistent_29_pose_first_order_complete_JSON_20261111_v1/persistent_29_pose_scope.json)

v266 暖左 D2/D3 的幅度、对齐和向量 MSE 收益，以及冷段右手 D3 相对无保护步降低 0.020479 m/s³，均来自既有有限证据。完整筛查仍为 67 项代价越门升、9 项余弦降。原姿态、幅度、表情、协调和完整代价保留。自然度、语音协调、原 neural 最终 RNG/flags、旧 U2 S 点积与旧 STOP 保持原记录。 [收益与退化](../../logs/c010_persistent_29_pose_first_order_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次。2 原生基点、9 个复核 VJP、29 姿态 VJP、2 物理 AD、4 FD、4 FK / 4 Torch FK 和 29 实际投影。无安装、有限端点、持久更新或训练。总计 45.328s，worker 42.297s，退出与回读 1.282s。准备 201.238s，传输与预检 5.203s 单计。两个本地准备检查在启动前纠正，已生成文件以相同字节复用。原生双 0、全状态恢复、无残留，29 项 SHA 匹配。 [时间、调用和资源](../../logs/c010_persistent_29_pose_first_order_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步检验原半径能否保留九项暖段和冷段响应，并让固定 29 项姿态按各自门限归一后的均值下降一个门限单位。该证书先筛查共同下降目标的步长，逐项姿态与完整质量仍需后续验证。 [下一单元](../../logs/c010_persistent_29_pose_first_order_complete_JSON_20261111_v1/next_single_unit.json)
