# C-010 结果与讨论 v300 · 暖右全段 D2 零响应的一阶可行性

2026-11-11，本轮触发 UTC 2026-11-11T04:09:53.216Z。接续 [v299 的全段门限反事实](2026-11-11-c010-results-discussion-draft-v299.md) 与 [v294 十九响应证书](2026-11-11-c010-results-discussion-draft-v294.md)。原 E9、t = 0.25 两种前缀基点重现十九个表示梯度。新增暖右全段 D2 预测 RMS 的表示梯度，固定前缀，验证 18 个前缀内、2 个跨前缀和 12 个自由段内差分的平方和及原幅度过高分支。最大绝对值物理坐标位于第 25 帧、关节 3、轴 0，AD 与中心差分偏差 2.21e-10，通过原容差。 [支持、梯度与物理核验](../../logs/c010_warm_right_full_D2_twenty_Gram_CPU_20261111_v1/readback/warm_right_full_D2_Gram_role.json)

**全段 D2 零响应与原十九项响应在原半径内一阶可行。** 最小平方范数与原半径平方之比为 [0.331034050714, 0.331117574234]，最小步长约原半径的 **57.54%**。新增全段 D2 约束增加的平方比例为 [8.5286213378e-07, 1.89152178972e-06]，第二十主元区间为 [0.0178750404844, 0.0179837516334]。两种区间通道的二十个主元均严格为正。 复用 190 个 Gram 项，新增 19 个交叉点积和一个自点积。固定顺序求解，无正则或搜索。零响应给原幅度门限保留一阶余量，结果覆盖同一基点的表示梯度，有限转移仍待验证。 [完整区间证书](../../logs/c010_warm_right_full_D2_twenty_Gram_CPU_20261111_v1/readback/warm_right_full_D2_twenty_full_radius_Gram.json)

v295 的暖右 D1 局部收益及九项姿态中五项回门仍成立，完整筛查仍有 37 项越门升高、5 项余弦下降。暖右全段 D2 幅度与暖段关节 16 的新增退化仍保留。自然度、语音协调、原 neural 最终 RNG/flags、旧 U2 S 点积保留未知。本轮没有新有限质量端点。 [收益、退化及未知](../../logs/c010_warm_right_full_D2_twenty_Gram_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次，2 原生根、20 VJP、1 物理 AD、2 FD、20 个新 Gram 项。参数方向构造、安装、训练和 ODE 均为 0。worker 26.078s，全程 29.703s，退出回读 1.422s。源准备 318.272s，传输预检 6.453s，分开计时。原生双 0、状态恢复、34 SHA。 [资源和退出](../../logs/c010_warm_right_full_D2_twenty_Gram_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步用唯一有限步验证全段 D2 幅度能否回门，同时保留原局部收益并核对完整代价。 [冻结下一单元](../../logs/c010_warm_right_full_D2_twenty_Gram_complete_JSON_20261111_v1/next_single_unit.json)
