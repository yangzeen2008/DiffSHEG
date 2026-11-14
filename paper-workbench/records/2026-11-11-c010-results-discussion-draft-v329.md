# C-010 结果与讨论 v329 · 暖右 D1 对齐有限改善，原绝对筛查仍失败

2026-11-11，触发 UTC 2026-11-11T07:42:56.873Z。接续 [v328 单一投影越门回执](2026-11-11-c010-results-discussion-draft-v328.md)。同一 E9、t = 0.25、噪声及两种原前缀条件，复原精确 v322，按冻结的单项残差补偿构造一次修正。仅对暖右晚段 D1 的理想目标加入已存有符号残差 1.58838108e-06。四项实际投影沿用原目标与容差，两个半径均通过。实际增量 L2 为 5.05770048e-06，相对原基点总 L2 为 0.00119389466。 [投影与半径](../../logs/c010_v322_late_right_D1_active_residual_compensated_CPU_20261111_v1/readback/v329_four_signed_projection_qualification.json)

**冻结有限局部假说得到支持。** 相对 v322，暖段右手起点 23–32 的 D1 余弦变化 +7.35364251e-05，预测 RMS 变化 -3.31497634e-08 m/s，向量残差 RMS 变化 -8.57285808e-05 m/s。全段右手 D1 余弦直接提高 5.66188889e-05，清除这一项原基点余弦下降。暖段左手全段最大跨度帧对 [15, 33] 保持，误差直接变化 +5.77752225e-07 cm。暖段左手跨前缀 D3 余弦直接变化 -2.06498568e-06，在冻结保护范围内。全部旧局部门限及表情负对照通过。 [有限端点](../../logs/c010_v322_late_right_D1_active_residual_compensated_CPU_20261111_v1/readback/v322_late_right_D1_active_residual_compensated_descent.json)

| 对照 | 越门升高 | 越门下降 | 余弦下降 |
|---|---:|---:|---:|
| 原基点 | 31 | 92 | 4 |
| v303 | 5 | 55 | 1 |
| v322 | 6 | 24 | 14 |

相对 v322，原基点账本清除 5 项越门升高和 1 项余弦下降，未新增原基点代价键。直接对 v322 的 6 项越门升高含冷段左手最大跨度两个重叠读数，误差升高 2.08677174e-05 cm，以及暖右跨前缀 D2/D3 的幅度和向量残差各两项。原绝对联合筛查失败，三个对照的余弦未知均为 0。结论限于同一输入、同一修正和两种重叠前缀。自然度、语音协调、跨样本转移、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。v328 安装前 STOP 和 claim 保留。 [完整 94/306/30](../../logs/c010_v322_late_right_D1_active_residual_compensated_CPU_20261111_v1/readback/v329_original_and_v303_full_quality.json)

固定主机一次，7 个原生根、34 个 G-private VJP、9 个 FK、9 个 Torch FK、14 项实际投影，3 次临时安装和 3 次恢复。双原生退出码 0/0，57 项独立 SHA。训练、ODE 与持久更新为 0。worker 62.172s、全程 65.938s、退出回读 1.704s，源准备 70.438s、传输和预检 8.078s 分记。 [资源与恢复](../../logs/c010_v322_late_right_D1_active_residual_compensated_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步仅用已存暖段右手跨前缀 D2、D3 两项读数，检验相对 v322 的向量残差代价是否由幅度变化主导。 [冻结下一单元](../../logs/c010_v322_late_right_D1_active_residual_compensated_complete_JSON_20261111_v1/next_single_unit.json)
