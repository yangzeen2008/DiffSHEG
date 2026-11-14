# C-010 v511 · 接缝能量收紧端点界，未新增符号判定

更新于 2026-11-12。延续 v510 的 20 个真实已发布 I/AT 用例。每个提交边界 b 的三条接缝差分连接加速度节点 `b−1,b,b+1,b+2`。两端是段内端点，中间是跨接缝二阶差分。三条路径互不重叠。两端列正交且范数为 1，中间两列的 Gram 矩阵为 `[[2,−1],[−1,2]]`，最大特征值为 3。

令 `P=6A接缝²`、`T=9Δt²J接缝²`。接缝差分范数由两类节点的作用相加，三角不等式给出 `√T≤√B邻接+√(3P)`。八个段内端点能量 `B` 包含六个接缝邻接端点，所以 `B≥(√T−√(3P))₊²`。用有理数包住根号，并以平方不等式独立检查严格负号。由 `C/E=1−Q/2−B/(2E)` 收紧内积上界。

AT 的 20 例中有 9 例得到正的端点能量下界，其中两例原来尚未判定为负。新界仍不足以确定这两例的符号。**新增 AT 负、GT 正用例为 0/20**，冻结预测未获支持。原 9 个双符号证书继续成立，且均有 AT 相对 I 的幅度块退化。I 的双符号数也仍为 9。

本轮确定现有接缝能量可以收紧部分上界，但不能增加该面板的双符号证据。若要进一步确定剩余符号，需要更紧的端点能量信息或直接内积统计。结论限于原一次匹配日程的标量，未新增动作质量观测或定位 FM 抖动成因。原三个 REGRESSION_STOP、完整姿态、幅度、表情成本、自然度、协调及原 neural 最终 RNG/flags 的未知保留。

唯一下一步为 `C010_IAT_WORLD_WRIST_ROUGHNESS_SEED_PAIRING_CONTRAST`，用原固定两种子与 I/AT 的匹配结果，比较推理种子切换和训练配对对段内 Q 的有限影响。

[全部端点与内积界](../../logs/c010_world_wrist_seam_endpoint_energy_dot_bound_JSON_20261111_v1/seam_endpoint_energy_dot_bounds.csv) · [核验与原成本](../../logs/c010_world_wrist_seam_endpoint_energy_dot_bound_JSON_20261111_v1/world_wrist_seam_endpoint_energy_dot_bound.json) · [唯一下一步](../../logs/c010_world_wrist_seam_endpoint_energy_dot_bound_JSON_20261111_v1/next_single_unit.json)
