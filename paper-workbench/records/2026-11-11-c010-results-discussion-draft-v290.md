# C-010 结果与讨论 v290 · 暖右首个自由帧 D1 幅度保护的有限迁移

2026-11-11，本轮触发 UTC 2026-11-11T02:52:22.073Z。接续 [v289 十八响应证书](2026-11-11-c010-results-discussion-draft-v289.md)。固定原 E9、t=.25、两种前缀、输入和目标，暂装一次 G-private FP32 最小步长状态。安装前核验实际步长及十八个有符号投影，评分后立即恢复。 [预装验收](../../logs/c010_warm_right_D1_amplitude_eighteen_finite_CPU_20261111_v1/readback/actual_signed_protection_qualification.json)

**暖右 19→20 帧 D1 幅度误差下降 0.000614389117 m/s。** 预测幅度仍高于目标，下降超过冻结的半个 v282 收益门限 0.000307763360 m/s。实际一阶投影约 -0.000615359664 m/s，有限差与其相差约 +0.000000970547 m/s，低于原幅度门限。暖右跨前缀和全段 D1 向量残差均回到各自原门限内。 [幅度、余项和三支撑](../../logs/c010_warm_right_D1_amplitude_eighteen_finite_CPU_20261111_v1/readback/warm_right_D1_amplitude_and_residual_finite.json)

| 暖右 D1 向量残差 RMS | 相对原基点 | 相对 v286 | 原门限 | 冻结验收 |
|---|---:|---:|---:|---|
| 全段 | +0.000015896006 | -0.000027692904 | 0.000027909446 | 通过 |
| 跨前缀，19→20 | -0.000534321744 | -0.000586351645 | 0.000042905440 | 通过 |
| 段内 | +0.000076705853 | +0.000008278835 | 0.000037035481 | 段内观察 |

单位 m/s。段内仍越原门限。相较 v286，跨前缀单个差分的平方残差和减少 0.000385600386 m²/s²，段内增加 5.82094121e-05 m²/s²，抵消部分改善；从补集推得的前缀内变化 -2.57e-16 m²/s²。全段净减少 0.000327390974 m²/s²。

v286 全部局部门限保留。固定幅度 D3 对齐代价暖左和暖右分别变化 -0.080205207、-0.014025092 m/s³。完整 D3 向量残差暖左跨前缀 -1.587537、暖左段内 -6.431119、暖右跨前缀 -0.222741 m/s³。29 项姿态归一化均值下降 0.974019，17 项解除原越门上升。表情负对照一致。 [局部门限和端点](../../logs/c010_warm_right_D1_amplitude_eighteen_finite_complete_JSON_20261111_v1/right_D1_amplitude_finite_scope.json)

**完整筛查仍失败。** 相较 v286，越门升高 45→40，解除 5 项且无新增；余弦下降 6→5，解除暖右跨前缀 D2，且无新增。剩余越门升高中有 21 项姿态。v282 对照中的三个新增姿态代价仍保留。 [完整代价迁移](../../logs/c010_warm_right_D1_amplitude_eighteen_finite_CPU_20261111_v1/readback/D3_bilateral_crossing_internal_finite.json)

有限干预效应适用于固定样本、权重和两种前缀。实际 L2 为 0.001192756165，较 v286 增加 0.000000222338。自然度、语音协调、原 neural 最终 RNG/flags 和旧 U2 S 点积仍未知。研究及退出回读 37.313 s，准备 161.207 s、传输预检 5.921 s 分计。唯一临时状态已恢复，原生双 0、41 份 SHA。 [全部调用和代价](../../logs/c010_warm_right_D1_amplitude_eighteen_finite_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步用五个已存匹配端点检验剩余 21 项越门姿态中，是否至少半数在相同前缀条件、相同关节上持续越门。 [下一单元](../../logs/c010_warm_right_D1_amplitude_eighteen_finite_complete_JSON_20261111_v1/next_single_unit.json)
