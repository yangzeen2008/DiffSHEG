# C-010 结果与讨论 v263 · 最小剂量退化的有限奇偶分解

2026-11-11，本轮触发 UTC 2026-11-10T23:42:49.018Z。接续 [v262 的最小剂量正负步](2026-11-11-c010-results-discussion-draft-v262.md)。

**多数退化来自两臂共同上升的假说被否决。** 在 v262 下降臂固定的 69 项越门上升中，3 项在反向臂也越门上升，66 项在反向臂越门下降。严格多数阈值为 35 项。66 项包括 29 项姿态、24 项世界幅度或跨度、11 项世界向量残差和 2 项原生损失。共同上升是冷、暖两层的原生加速度重构损失，以及暖左自由段成对距离 RMS 误差。 [固定 69 项分组与完整原代价](../../logs/c010_minimum_dose_parity_complete_JSON_20261111_v1/minimum_dose_finite_parity_scope.json)

对每一原读数分别取偶量 E = (下降臂 + 反向臂)/2 − 基点、奇量 O = (下降臂 − 反向臂)/2。E − |O| 等于两个端点变化的较小值，所以越过原基点 guard 意味两臂共同越门上升。O − |E| 越门且反向下降意味着退化随方向翻转。全部 306 项沿用各自原单位和门限。验证原 binary64 分类和表示读数的精确有理分类一致，保存 Float/80 位 Decimal 外包区间。另保存 30 项无量纲余弦的原始方向及奇偶差，分母只用 69 项代价。 [306 逐项](../../logs/c010_minimum_dose_parity_JSON_CPU_20261111_v1/readback/cost_parity_rows.json) · [30 余弦](../../logs/c010_minimum_dose_parity_JSON_CPU_20261111_v1/readback/raw_cosine_parity_rows.json)

本轮缩小了全局退化究竟集中在两臂共享变化还是随方向变化的疑问。两臂实际 FP32 位移轻微偏离精确反对称，有限奇量可能包含高阶、量化和其他响应。66 项的结果支持优先查方向相关的代价，仍需直接梯度证据定位一阶贡献。

v262 暖左两阶幅度、对齐和向量 MSE 同时改善的局部结论保留。该下降臂 69 项代价越门升、11 项余弦降，完整质量仍失败且方向保持关闭。原姿态、幅度、表情、协调和所有其它代价、旧 STOP、自然度、语音协调、原 neural 最终 RNG/flags 和旧 U2 S 点积未知保留。 [质量与边界](../../logs/c010_minimum_dose_parity_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次，306 代价、30 余弦、3 有理夹具。模型、数组、AD、FK、新点积、安装、端点评分和训练均为 0。总计 3.469s，worker 1.109s，退出与回读 1.312s。准备 107.227s，含探针 1.610s，传输与预检 2.360s 单计。Python RNG 与资源核验通过，原生双 0、无残留，14 项 SHA 匹配。 [时间与资源](../../logs/c010_minimum_dose_parity_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步在冷段右手自由 D3 向量残差 RMS 上检验原实际奇位移的一阶贡献。该行是随方向翻转的明确退化，直接投影可检验它在固定基点是否已经出现。 [下一单元](../../logs/c010_minimum_dose_parity_complete_JSON_20261111_v1/next_single_unit.json)
