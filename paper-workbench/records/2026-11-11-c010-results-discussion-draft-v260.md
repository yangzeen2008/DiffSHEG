# C-010 结果与讨论 v260 · 暖左 D2 幅度在七项一阶保护下的可控性

2026-11-11，本轮触发 UTC 2026-11-10T23:26:48.813Z。接续 [v259 的 D3 向量切向能量](2026-11-11-c010-results-discussion-draft-v259.md)。

**暖左 D2 预测 RMS 有独立的一阶分量。** 投影除去 A、S、W、Cw、D3 RMS、D2 对齐及 D3 对齐七项后，D2 RMS 梯度正交残差平方范数的比例为 [0.0261914914467, 0.0261968190667]，约 2.62%，下界严格为正。在该基点的表示梯度几何中，存在使 D2 幅度下降并让七项一阶响应为零的理想方向。剩余分量较小，单项可控性给不出原步长内多项联合目标的可行性。 [Gram 与 Schur 区间](../../logs/c010_warm_left_D2_RMS_Gram_complete_JSON_20261111_v1/D2_RMS_Gram_scope.json)

固定 E9、t = 0.25，GT20 暖左 14 个自由帧、12 个 D2 向量。原 9 分量和 306 读数精确，预测 D2 RMS 与旧读数在 1e−10 内一致。物理 AA、目标 AA、目标 D2 向量 SHA 精确匹配 v249。新增 RMS 物理梯度最大绝对值坐标位于 frame 23 / joint 0 / axis 2，按原 1e−6 rad 固定中心差分。AD 25.6939839457，FD 25.6939839438，绝对差 1.87558e-09，资格覆盖一个坐标。旧七梯度的 SHA、范数和 None 名单一致。 [物理资格](../../logs/c010_warm_left_D2_RMS_Gram_CPU_20261111_v1/readback/D2_RMS_physical_qualification.json)

36 项上三角 Gram 中精确复用 28 项，新增 8 项均含 D2 RMS。归一化后两种来源区间均经定向有理 LDL，七项保护块正定，最小特征值下界 2.1620216e-06，条件数保守上界 1.10938e+06。本轮减少的是 D2 幅度在固定其余一阶响应时是否完全受制的疑问。固定窗口之外、可实现 FP32 位移和有限步全部质量仍待验证。

v259 的 D3 能量相容与 v257 中点偏差保留。v256 下降臂的 75 项越门上升和 9 项余弦下降、D3 残差 MSE 上升及两臂幅度增长仍成立，固定探针保持关闭。原姿态、表情、协调和所有其它代价沿用旧账本。自然度、语音协调、原 neural 最终 RNG/flags 与旧 U2 独立 S 点积仍未知。 [完整代价与边界](../../logs/c010_warm_left_D2_RMS_Gram_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

固定主机一次，2 原生基点、8 G-private VJP、1 物理 AD、2 FD、4 FK / 6 Torch FK、28 项复用与 8 项新点积。方向构造、安装、端点评分和训练均为 0。总计 17.203s，worker 14.109s，独立退出与回读 1.250s。准备 93.605s，含探针 1.625s，传输与预检 4.359s 单计。全状态恢复、原生双 0、无残留，24 项 SHA 匹配。 [资源账本](../../logs/c010_warm_left_D2_RMS_Gram_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步用已存 8×8 Gram 计算固定四项目标的最小剂量。目标为抵消 v256 下降臂的两阶 RMS 增量，并保留各半的原一阶对齐收益，同时令 A、S、W、Cw 的一阶响应为零。 [下一单元](../../logs/c010_warm_left_D2_RMS_Gram_complete_JSON_20261111_v1/next_single_unit.json)
