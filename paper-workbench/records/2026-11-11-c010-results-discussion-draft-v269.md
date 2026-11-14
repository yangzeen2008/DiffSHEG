# C-010 结果与讨论 v269 · 姿态均值保护的有限迁移

2026-11-11，本轮触发 UTC 2026-11-11T00:25:19.705Z。接续 [v268 的十项响应证书](2026-11-11-c010-results-discussion-draft-v268.md)。

**同一个受保护有限步通过姿态、暖段与冷段的预定目标，完整质量筛查仍失败。** 固定 29 项姿态按原门限归一后的均值，相对同一基点由 v266 的 +4.747621 变为 -0.983779，达到至少下降 0.5 个门限单位的判据。15 项退出越门上升集合，达到预定的 15 项门槛。其中 10 项越门下降，5 项未越门。仍有 14 项越门上升，冷暖各 7 项。 [逐项姿态及最大退化](../../logs/c010_pose_aggregate_protected_finite_CPU_20261111_v1/readback/pose_finite_rows.json)

| 暖段左手 | 预测 RMS 变化 | 对齐损失变化 | 向量 MSE（基点 → 本轮） |
|---|---:|---:|---:|
| D2 | -0.141850 | -0.115834 | 6.257959 → 5.104415 |
| D3 | -3.947522 | -0.148712 | 4341.618564 → 3542.780430 |

暖段两阶预测 RMS 仍高于目标。冷段右手 D3 残差相对原无保护步低 0.020646993 m/s³，相对基点高 0.001398365 m/s³，低于原门限 0.010089205 m/s³。两分层输入、目标、表情分支和物理表情负对照逐值一致。 [暖段、冷段与表达读数](../../logs/c010_pose_aggregate_protected_finite_complete_JSON_20261111_v1/pose_aggregate_finite_scope.json)

306 项代价为 80 降、52 升、52 项非零未判、122 项精确不变。30 项余弦为 21 升、9 降。相对 v266，移出的 15 项全部是预定姿态，越门上升集合未新增成员，余弦下降集合相同。当前最大门限归一化退化是暖左自由段最大跨度误差，从 0.028876023 增至 0.054567704 cm。两端原始最大跨度均低于同一个目标。 [完整 306 项与 30 项余弦](../../logs/c010_pose_aggregate_protected_finite_CPU_20261111_v1/readback/pose_aggregate_protected_descent.json)

固定 E9、t = 0.25，十项实际 FP32 投影均通过才安装唯一临时状态。姿态均值投影区间 [-0.999950072, -0.999946743]。实际剂量比 v266 多 7.62428425e-07，证据覆盖此次方向与剂量构成的完整干预及固定样本。未建立全质量联合改善、自然度或语音协调。原 neural 最终 RNG/flags、旧 U2 S 点积、I/AT 及既有负结果、STOP 和 claim 保留。 [实际投影和质量边界](../../logs/c010_pose_aggregate_protected_finite_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次，4 原生状态/分层、10 VJP、6 FK / 6 Torch FK、10 实际点积、1 临时状态及恢复，0 训练、持久更新或 ODE。总计 27.641s，worker 24.328s，独立退出和回读 1.312s。准备 126.890s，传输与预检 5.187s 单计。原生双 0、全状态恢复、无残留，30 项 SHA 匹配。 [时间、调用和资源](../../logs/c010_pose_aggregate_protected_finite_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步以最大剩余代价为对象，检验原暖左最大跨度帧对的一阶误差沿实际受保护步是否已越过原门限。 [下一单元](../../logs/c010_pose_aggregate_protected_finite_complete_JSON_20261111_v1/next_single_unit.json)
