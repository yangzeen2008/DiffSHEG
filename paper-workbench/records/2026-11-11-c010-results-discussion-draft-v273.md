# C-010 结果与讨论 v273 · 跨度修复的双侧一阶收益与代价

2026-11-11，本轮触发 UTC 2026-11-11T00:50:20.079Z。接续 [v272 的十一响应有限步](2026-11-11-c010-results-discussion-draft-v272.md)。

**同一实际修复位移的一阶响应同时降低暖左跨度 RMS 误差、抬高暖右 D3 幅度误差。** 比较的是 v272 与 v269 两个实际 FP32 位移之差，在原 E9、t = 0.25 基点投影。两项定向投影均超过各自原门限，且与已存有限对照同号、量级接近。 [双侧投影和物理资格](../../logs/c010_span_correction_tradeoff_first_order_CPU_20261111_v1/readback/span_correction_tradeoff_rows.json)

| 代价 | 单位 | 一阶投影 | 已存有限差 | 原门限 | 有限差减投影 |
|---|---|---:|---:|---:|---:|
| 暖左自由段成对跨度 RMS 误差 | cm | [-0.008214083165, -0.008214082575] | -0.008285663056 | 1.10482978e-05 | [-7.15804811e-05, -7.15798918e-05] |
| 暖右自由段 D3 幅度误差 | m/s³ | [+0.017698399060, +0.017698464839] | +0.017482355624 | 0.008554352 | [-0.000216109215, -0.000216043436] |

两次原位移及其虚拟方向、FP32 存储差分 SHA 复现。差直接由两组虚拟 FP32 参数值精确重建，范数 0.0001558527832，未安装。左侧是 14 个自由帧的 91 对距离 RMS，原基点及两有限端点均欠幅。右侧是 11 个自由 D3 向量的预测 RMS，三个状态均过幅。每项各做一个预定最大绝对值物理坐标的 AD/中心差分核验，两项分别相差 8.09e-10、4.97e-08。区间仅覆盖表示点积的舍入，有限余项来源和因果份额仍未识别。 [实际位移身份](../../logs/c010_span_correction_tradeoff_first_order_CPU_20261111_v1/readback/span_correction_delta_identity.json)

v272 左手最大跨度、暖段、冷段和姿态局部收益保留。暖左跨度 RMS 虽较 v269 改善，仍是当前最大门限归一化退化，暖右 D3 幅度误差仍是唯一新越门项。完整筛查仍有 50 项代价越门升、9 项余弦降。本轮没有新有限动作质量证据。自然度、语音协调、原 neural 最终 RNG/flags、旧 U2 S 点积、I/AT 负结果和旧 STOP、claim 保留。 [收益与退化](../../logs/c010_span_correction_tradeoff_first_order_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次。2 原生基点、11 个复核及 2 个新 VJP、2 物理 AD、4 FD、4 FK / 8 Torch FK、2 个新投影、2 虚拟位移，0 参数安装、端点评分、训练、持久更新和 ODE。总计 27.516s，worker 24.313s，退出与回读 1.344s。准备 185.059s，传输和预检 5.438s 单计。原生双 0、全状态恢复、无残留，29 项 SHA 匹配。 [时间、调用和资源](../../logs/c010_span_correction_tradeoff_first_order_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步检验在原半径内，十一项既有响应能否与左手跨度 RMS 欠幅减半、右手 D3 幅度误差一阶零响应同时实现。 [下一单元](../../logs/c010_span_correction_tradeoff_first_order_complete_JSON_20261111_v1/next_single_unit.json)
