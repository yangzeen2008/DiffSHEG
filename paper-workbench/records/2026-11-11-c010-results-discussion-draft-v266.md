# C-010 结果与讨论 v266 · 冷段 D3 保护的有限迁移

2026-11-11，本轮触发 UTC 2026-11-11T00:02:19.329Z。接续 [v265 的九项一阶响应证书](2026-11-11-c010-results-discussion-draft-v265.md)。

**受保护下降步保留暖段局部收益，并消除冷段右手 D3 残差的越门上升。** 冷段右手 D3 向量残差 RMS 在基点为 100.792054373 m/s³，无保护下降步为 100.814099731 m/s³，保护步为 100.793620478 m/s³。保护步相对基点仍增 0.001566105 m/s³，低于原门限 0.010089205。相对无保护下降步降低 0.020479254 m/s³，超过同一门限。 [冷段读数与原对照](../../logs/c010_cold_right_D3_protected_finite_complete_JSON_20261111_v1/cold_right_D3_protected_finite_scope.json)

| 暖段目标 | 预测 RMS 变化 | 对齐损失变化 | 向量 MSE（基点 → 保护步） |
|---|---:|---:|---:|
| D2 | -0.141894 | -0.115831 | 6.257959 → 5.104241 |
| D3 | -3.949136 | -0.148711 | 4341.618564 → 3542.596925 |

预测 RMS 单位分别为 m/s² 和 m/s³，向量 MSE 分别为 m²/s⁴ 和 m²/s⁶。两阶预测 RMS 仍高于目标。原两层输入、目标、表情分支和物理表情负对照逐值一致。 [逐项读数](../../logs/c010_cold_right_D3_protected_finite_CPU_20261111_v1/readback/cold_D3_protected_descent.json)

**完整筛查仍失败。** 306 项为 69 降、67 升、48 项非零未判和 122 项精确不变，原始上升为 88 项。30 项余弦为 21 升、9 降。相对无保护下降步，退出越门上升集合的两项是冷段右手 D3 残差的全 34 帧和自由区间口径，两者在无前缀下覆盖相同内部模板。退出余弦下降集合的两项是同一冷段右手 D2 的对应口径。其余 67 项越门上升、9 项余弦下降均已在旧下降步出现。29 项原有方向翻转的姿态越门上升全部保留。 [完整 306 与 30](../../logs/c010_cold_right_D3_protected_finite_complete_JSON_20261111_v1/cold_right_D3_protected_finite_scope.json)

固定 E9、t = 0.25、同一基点和两原生分层。九项实际 FP32 投影均在预定门限内才安装唯一临时 G-private 状态。冷段投影区间 [9.76026248e-06, 1.00591406e-05] m/s³，冻结上限 0.00102617808 m/s³。相对无保护步，实际范数相差 +3.47813394e-09。两种方向及其实际剂量共同构成有限对照，因果结论覆盖这次受保护干预整体及固定读数。自然度、语音协调、原 neural 最终 RNG/flags 和旧 U2 S 点积仍未知。I/AT、v256、v262 负结果、旧 STOP 和 claim 保留。 [投影与恢复](../../logs/c010_cold_right_D3_protected_finite_CPU_20261111_v1/readback/actual_signed_protection_qualification.json)

固定主机一次。4 原生状态/分层、9 VJP、6 FK / 6 Torch FK、9 实际点积、1 临时状态及独立恢复，0 训练、持久更新和 ODE。总计 25.938s，worker 22.937s，退出与回读 1.297s。准备 228.728s，传输和预检 5.046s 单计。原生双 0、状态恢复、无残留，28 项 SHA 匹配。 [时间、调用和资源](../../logs/c010_cold_right_D3_protected_finite_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步冻结仍越门上升的 29 项方向相关姿态代价，检验其中是否有至少 15 项的一阶投影已经超过各自原门限。 [下一单元](../../logs/c010_cold_right_D3_protected_finite_complete_JSON_20261111_v1/next_single_unit.json)
