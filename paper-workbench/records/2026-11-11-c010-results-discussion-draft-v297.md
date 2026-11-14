# C-010 结果与讨论 v297 · 原基点一阶投影只解释部分暖右 D2 幅度增量

2026-11-11，本轮触发 UTC 2026-11-11T03:48:52.921Z。接续 [v296 帧支撑定位](2026-11-11-c010-results-discussion-draft-v296.md)。原 E9、t = 0.25 的两层基点、输入与目标逐值匹配。从原基点重建 v290 和 v295 的方向与实际 FP32 位移 SHA。直接相减两个舍入状态，74,978,237 个坐标的实差在 FP64 中精确表示。两个候选均未安装。 [两端点位移和投影回执](../../logs/c010_warm_right_free_D2_amplitude_actual_difference_CPU_20261111_v1/readback/warm_right_free_D2_actual_difference_attribution.json)

**原基点投影为正，但只解释有限增量的 49.10%。** 暖右自由段内 D2 幅度在起点 20–31 的 12 个差分上测量，预测始终高于固定目标。原基点的一阶区间为 [+1.08168965105e-05, +1.08172647324e-05] m/s²，已存 v295−v290 有限增量为 +2.20294511122e-05 m/s²。有限减一阶余项为 [+1.12121863798e-05, +1.12125546017e-05] m/s²，整个区间超过冻结上限 5.50736277805e-06 m/s²，拒绝预注册的定量充分性假说。物理最大绝对值坐标位于第 25 帧、关节 3、轴 0，AD 与中心差分偏差为 9.95e-10，通过原容差。原基点区间控制表示梯度与实际差的数值点积，两端点余项尚未分解。 [物理导数](../../logs/c010_warm_right_free_D2_amplitude_actual_difference_CPU_20261111_v1/readback/warm_right_free_D2_amplitude_physical.json)

v295 的持续九项姿态中五项回到原门限内，暖右 D1 的原局部收益仍成立。暖右 D2 全段预测幅度平方和相对 v290 的新增量有 80.86% 来自自由段内。完整筛查仍有 37 项代价越门升高、5 项余弦下降，暖段关节 16 与暖右全段 D2 幅度是两个新增越门项。结论限于同一输入和原有两种前缀条件。表情负对照保持，自然度、语音协调、原 neural 最终 RNG/flags 和旧 U2 S 点积仍未知。 [收益、退化和未知](../../logs/c010_warm_right_free_D2_amplitude_actual_difference_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次，2 原生根、20 VJP、1 物理 AD、2 FD、1 个认证点积，参数安装、训练和 ODE 均为 0。worker 29.172s，全程 32.844s，退出回读 1.344s。源准备 196.330s，传输预检 6.969s，分开计时。原生双 0、状态恢复、35 SHA。 [资源与退出](../../logs/c010_warm_right_free_D2_amplitude_actual_difference_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步在 v290 实际状态测同一方向的局部导数，检验原基点余项能否由改变求导基点解释。限定只多做一次暖段原生根，仍使用原四分之一余项门限。 [冻结下一单元](../../logs/c010_warm_right_free_D2_amplitude_actual_difference_complete_JSON_20261111_v1/next_single_unit.json)
