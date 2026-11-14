# C-010 v308 · 原生 STOP 与已存有限读数核验

2026-11-11，触发 UTC 2026-11-11T05:19:24.305Z。接续 [v307 五项一阶可行证书](2026-11-11-c010-results-discussion-draft-v307.md)。按原固定矩阵求唯一修正，在 FP64 累加后一次舍入 FP32。实际增量 L2 为 1.15936332e-05，相对原基点总 L2 为 0.00119327442。五项实际投影与两半径均通过，完成一次新端点的两种前缀原生前向。两次临时安装都完整恢复。 [实际投影及半径](../../logs/c010_v303_cold_left_max_five_finite_CPU_20261111_v1/readback/v308_five_signed_projection_qualification.json)

**原运行以 STOP 退出。** 本轮合并的姿态段把比较函数名 `direction` 重绑为字符串，最后与 v303 的比较调用失败。原生双退出码 1，原 claim、源码及 STOP 保留，原 worker 无终态结果。独立复现异常后，在新补丁中仅改姿态变量名，验证原比较函数 AST 保持一致，使用已写出的非封存标量回执完成受影响的成对比较。修复验证调用模型、AD、FK 和远端均为 0。冷段最大帧对没有写入回执，仍未知。 [STOP 与代码修复](../../logs/c010_v303_cold_left_max_five_finite_STOP_complete_JSON_20261111_v1/closed_stop_and_repair.json) [补丁](../../logs/c010_v303_cold_left_max_five_finite_STOP_complete_JSON_20261111_v1/postprocessor_name_fix.patch)

**有限标量支持冷段跨度收益。** 相对 v303，冷段左手最大跨度误差减少 0.003153773 cm，达到一阶目标的 99.42%，超过冻结的最低幅度门限。同支撑成对跨度 RMS 误差变化 -8.63168281e-07 cm。暖右全段 D2 幅度误差和向量 RMS 分别变化 -2.15104047e-06 与 -3.61811957e-06 m/s²，暖关节 6 保持在原门限内。旧局部门限可从已写标量核对，九项姿态仍有 5 项回门，表情负对照精确匹配。完整冻结假说含未写出的冷段最大帧对，原判定保持未知。 [独立标量核验与全部读数](../../logs/c010_v303_cold_left_max_five_finite_STOP_complete_JSON_20261111_v1/saved_v308_scalar_readback.json)

**直接对 v303 的代价。** 原基点对照的 36 项越门升高和 5 项余弦下降集合一致。以 v303 为直接对照，有 7 项读数越门下降、3 项越门升高，另有 7 项暖段原始余弦下降，其中双手各阶跨前缀共 6 项。三项越门升高都在暖段左手跨度。全段最大跨度是原代价项，另外两项仍在原基点对应的越门线内或原改善侧。

| 暖段左手误差 | 相对 v303 变化 cm |
|---|---:|
| 全段成对跨度 RMS | +3.31784408e-05 |
| 全段最大跨度 | +0.00190815053 |
| 自由段内最大跨度 | +0.00164384516 |

该端点证据限于同一原输入、噪声与两种重叠前缀的一次 FP32 参数位移。原完整筛查失败。自然度、语音协调、跨样本转移、原 neural 最终 RNG/flags、旧 U2 S 点积与冷最大帧对保留未知。 [完整 94/306/30 核验](../../logs/c010_v303_cold_left_max_five_finite_STOP_complete_JSON_20261111_v1/saved_v308_scalar_readback.json)

固定主机一次，6 原生根、25 VJP、5 实际投影、8 FK 与 8 Torch FK、两次恢复，训练、ODE 和持久更新均为 0。worker 44.812s、全程 48.765s、退出回读 1.469s，46 项 SHA。源准备 229.366s、传输预检 7.609s 分记。 [时间及恢复](../../logs/c010_v303_cold_left_max_five_finite_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步对已存暖段左手自由段 91 对距离做同索引对照，核验最大帧对缩短时，其余 90 对能否解释成对跨度 RMS 的反向变化。 [冻结下一单元](../../logs/c010_v303_cold_left_max_five_finite_STOP_complete_JSON_20261111_v1/next_single_unit.json)
