# C-010 结果与讨论 v286 · 双手固定幅度对齐保护的有限迁移

2026-11-11，本轮触发 UTC 2026-11-11T02:24:51.651Z。接续 [v285 十七响应证书](2026-11-11-c010-results-discussion-draft-v285.md)。固定原 E9、t=.25、两种前缀、输入和目标。只暂装一次最小步长的 G-private FP32 状态。安装前核验实际步长和全部十七个有符号投影，评分后立即恢复。 [预装验收](../../logs/c010_warm_bilateral_D3_amplitude_held_seventeen_finite_CPU_20261111_v1/readback/actual_signed_protection_qualification.json)

| 跨前缀 D3 | 实际一阶投影 | 固定幅度有限差 | 冻结上限 | 有限差减一阶 | 原基点 → 新余弦 |
|---|---:|---:|---:|---:|---:|
| 暖左 | -0.104041238 | -0.080197911 | -0.005308280 | +0.023843326 | +0.761048867 → +0.761642768 |
| 暖右 | -0.014042371 | -0.014040631 | -0.007003140 | +0.000001740 | -0.000203609 → +0.000285530 |

除余弦外，单位 m/s³。两侧均通过。暖左余项仍超过原门限，约 +0.023843 m/s³，小于 v282 的约 +0.093433 m/s³。暖右余项约 +0.00000174 m/s³。两手原始跨前缀 D3 余弦均高于原基点。 [固定幅度的精确区间](../../logs/c010_warm_bilateral_D3_amplitude_held_seventeen_finite_CPU_20261111_v1/readback/bilateral_D3_amplitude_held_finite.json)

三项完整 D3 向量残差相对原基点分别变化，暖左跨前缀 -1.587478、暖左段内 -6.431305、暖右跨前缀 -0.223189 m/s³，均通过原门限。暖左成对跨度 RMS 误差 0.000990868 cm，最大跨度误差 0.013847448 cm，第 20、33 帧仍为唯一最大帧对。暖右段内幅度、冷右残差、两阶暖左段内门限及表情负对照均通过。29 项姿态归一化均值下降 0.973798，16 项退出原越门集合。 [局部门限与端点](../../logs/c010_warm_bilateral_D3_amplitude_held_seventeen_finite_complete_JSON_20261111_v1/bilateral_D3_amplitude_held_finite_scope.json)

**完整筛查仍失败。** 相对 v282，306 项中越门升高仍为 45，解除 7 项并新增 7 项。新增代价包括暖右 D1 全段和跨前缀向量残差、暖右跨前缀 D1 与全段 D2 幅度误差，以及三项姿态。30 项余弦下降从 10 减至 6，暖左跨前缀 D1–D3 与暖右跨前缀 D3 的下降解除，没有新增下降。 [完整代价迁移](../../logs/c010_warm_bilateral_D3_amplitude_held_seventeen_finite_CPU_20261111_v1/readback/D3_bilateral_crossing_internal_finite.json)

联合有限效应适用于固定输入、权重和两种前缀。实际 L2 为 0.001192533827，较 v282 增加 0.000017218104。方向和步长同时改变。自然度、语音协调、原 neural 最终 RNG/flags 和旧 U2 S 点积仍未知。研究及退出回读 36.375 s，准备 203.849 s、传输预检 6.078 s 分计。唯一临时状态已恢复，原生双 0、39 份 SHA。 [全部调用和代价](../../logs/c010_warm_bilateral_D3_amplitude_held_seventeen_finite_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步用已存端点按互斥帧支撑分解新出现的暖右 D1 全段残差，检验它是否主要集中在跨前缀的单个差分。 [下一单元](../../logs/c010_warm_bilateral_D3_amplitude_held_seventeen_finite_complete_JSON_20261111_v1/next_single_unit.json)
