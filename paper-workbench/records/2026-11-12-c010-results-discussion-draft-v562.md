# C-010 v562 · 固定空间旋转下的腕点代价

更新于 2026-11-12。**固定真值和 Spine 枢轴，对非静止腕点施加恒定空间旋转，可保持每侧 23 项腕幅度与导数模长误差、六项分侧原生臂姿态 MSE，同时改变双侧三个支持上的腕位置误差。** 已逐项匹配全部 52 个世界腕评分字段。

取旋转 Q∈SO(3) 与枢轴 c，令 p′ₜ=c+Q(pₜ−c)。任意帧对差满足 p′ᵢ−p′ⱼ=Q(pᵢ−pⱼ)，所以六个十帧块与整窗各自的两两距离 RMS 和最大值都不变。一至三阶差分是系数和为零的线性组合，Dᵏp′=Q Dᵏp。模长在每个模板上保持，因此整窗、段内和接缝的导数 RMS 模长与对应真值 RMS 的绝对差也保持。真值固定时，位置残差 p′−t 和向量差分残差 Dᵏp′−Dᵏt 可以变化。

若 Spine 上方世界旋转 Wₚ 恒定，源码的坐标基为 C，则把 Spine 局部旋转左乘 WₚᵀCᵀQCWₚ，可对其后代施加对应世界旋转。固定枢轴是此构造的条件。Spine 在四关节臂姿态分组之外，左右臂局部关节均保持。

| 每侧世界字段 | 数量 | 解析对照 |
|---|---:|---|
| 位置 RMS | 3 | 三个支持均从零上升 |
| 两两距离 RMS 与最大幅度误差 | 14 | 均保持零 |
| 速度、加速度、jerk 的 RMS 模长误差 | 9 | 均保持零 |

精确见证采用固定的左右肩偏移 10 cm、直臂 30 cm 和逐帧相位间隔 π/2 的圆周路径。起始预测等于固定真值，候选只将 Spine 转 π/2。每侧整窗、段内、接缝位置 RMS² 分别从零增至 2000、38400/19、1600 cm²。所有差分支持均有非零运动。段内一至三阶向量残差 MSE 分别从零增至 81、36450、16402500，单位依阶次为 m²/s²、m²/s⁴、m²/s⁶。完整表以精确平方量记录，保留位置与向量退化。

该反例说明幅度及导数模长匹配可以漏掉空间方向偏差，独立的位置代价能检出本例。它没有证明实际 AT/I 差异来自固定旋转，也没有重做 v126 四角或重开增益、投影路线。讨论 v5 的全部成本、三条 REGRESSION_STOP 以及自然度、语音协调、历史 producer 认证和原 neural 最终 RNG/flags 的边界保留。研究主机、模型、训练、原评分与数据传输均为零。

唯一下一步为 C010_IAT_BILATERAL_WRIST_COST_AMBIGUITY。核验两种肩部转动能否让两侧各自的全部腕部与臂姿态代价相等，同时改变双腕相对几何，判断单侧评分合用时仍有哪些协调信息缺失。

[52 个世界腕字段](../../logs/c010_IAT_world_wrist_rigid_rotation_cost_invariance_JSON_20261112_v1/world_wrist_rigid_rotation_field_invariance.csv) · [精确向量对照及边界](../../logs/c010_IAT_world_wrist_rigid_rotation_cost_invariance_JSON_20261112_v1/iat_world_wrist_rigid_rotation_cost_invariance.json) · [唯一下一步](../../logs/c010_IAT_world_wrist_rigid_rotation_cost_invariance_JSON_20261112_v1/next_single_unit.json)
