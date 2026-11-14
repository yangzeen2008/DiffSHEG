# C-010 结果与讨论 v294 · 九项姿态保护与十九响应的一阶可行性

2026-11-11，本轮触发 UTC 2026-11-11T03:25:52.630Z。接续 [v293 持续九项姿态归因](2026-11-11-c010-results-discussion-draft-v293.md)。在原 E9、t = 0.25、原输入和两种前缀条件下，保留 v289 十八个固定响应和原半径 0.00207367260242，新增持续九项姿态误差均值下降一个原门限单位的等式。十九个表示梯度 SHA 均重现，九项 SO(3) 读数、分支和门限权重匹配。两处物理坐标资格沿用 v293 的回执。 [角色、权重和梯度](../../logs/c010_persistent_nine_pose_nineteen_Gram_CPU_20261111_v1/readback/persistent_nine_pose_Gram_role.json)

**十九个既定响应在原半径内一阶可行。** 两条区间通道的十九个固定顺序 LDL 主元均严格为正。最小平方范数与原半径平方之比为 [0.331033197852, 0.331115682712]，对应最小步长约原半径的 **57.54%**。原十八项为 [0.330800093861, 0.330881917723]，新增九项姿态均值约束的平方比例为 [0.000233103991, 0.000233764990]，第十九主元区间为 [0.829743887494, 0.829749955433]。 复用原 171 个 Gram 条目，新增 18 个交叉点积和一个自点积。固定顺序求解，无正则或搜索。结论覆盖同一基点的表示梯度和十九个等式。 [完整区间证书](../../logs/c010_persistent_nine_pose_nineteen_Gram_CPU_20261111_v1/readback/persistent_nine_pose_nineteen_full_radius_Gram.json)

v293 在 v290 实际位移上测得持续九项的一阶均值升高 4.63605 个门限单位。本轮给出另一组一阶响应的可行性判定，尚无有限动作端点、逐关节收益或跨样本证据。v290 暖右 19→20 帧 D1 幅度误差下降 0.000614389 m/s，跨前缀及全段残差回到原门限内，段内 D1 仍越门。完整筛查仍有 40 项代价越门升高、5 项余弦下降，含 21 项姿态代价。表情负对照精确匹配，自然度、语音协调、原 neural 最终 RNG/flags 和旧 U2 S 点积仍未知。 [收益、退化与未知](../../logs/c010_persistent_nine_pose_nineteen_Gram_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次，2 原生根、19 VJP、19 新 Gram 项、171 复用。物理 AD/FD、提议构造、参数安装、训练及 ODE 均为 0。worker 25.094s，全程 28.281s，退出回读 1.328s。源准备 181.981s，传输和预检 6.641s，分开记录。原生双 0，状态恢复，33 SHA。 [资源和退出](../../logs/c010_persistent_nine_pose_nineteen_Gram_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步用唯一有限步检验原局部门限和九项均值能否同时通过，并要求九项中至少五项回到原门限内。 [冻结下一单元](../../logs/c010_persistent_nine_pose_nineteen_Gram_complete_JSON_20261111_v1/next_single_unit.json)
