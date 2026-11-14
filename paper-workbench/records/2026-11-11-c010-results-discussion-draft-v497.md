# C-010 v497 · 世界坐标手部 jerk 的段内和接缝误差

更新于 2026-11-12。沿用讨论 v5 和已完成的匹配 I/AT 比较，以发布的成本对齐五段录制、两个种子、左右手的 20 个组合。每个组合保留整窗、段内和真实提交接缝的 jerk RMS 对 GT 的绝对误差，以及整窗和六个 10 帧块的成对距离 RMS 幅度误差。原指标的 57 个三阶差分分为段内 48 个、跨第 30、40 或 50 帧提交接缝 9 个。核验全部 200 个唯一坐标与三组差值。

| 比较 | 整窗 jerk 误差改善 | 段内和接缝均改善 | 整窗改善中段内退化 | 整窗改善中接缝退化 | 整窗改善中幅度块退化 | 三处 jerk 误差均改善且幅度块退化 |
|---|---:|---:|---:|---:|---:|---:|
| AT_vs_I | 15 | 11 | 3 | 1 | 14 | 10 |
| I_vs_E9 | 18 | 15 | 0 | 3 | 18 | 15 |
| AT_vs_E9 | 19 | 16 | 0 | 3 | 19 | 16 |

AT 相对 I 的 15 个整窗 jerk 误差改善中，11 个在段内和接缝也都改善（73.3%），达到冻结的半数标准。另有 3 个段内退化、1 个接缝退化。整窗 jerk 误差改善的 15 个组合中，14 个仍有至少一个幅度块退化。三个 jerk 支持都改善的 11 个组合中，10 个仍有幅度块退化，只有 1 个的整窗幅度和六块幅度误差也全部改善。

本轮缩小了整窗收益是否只出现在某一个时间支持的未知，并保留了与幅度的权衡。比较是一次固定配对日程下的有限效应。相对 GT 的绝对误差下降没有给出自身 jerk 的变化方向，原始 jerk 高于还是低于 GT 和抖动成因仍待辨认。未新增动作观测，原三个 REGRESSION_STOP、其它姿态和表情代价、自然度、协调及原 neural 最终 RNG/flags 的未知均保留。

唯一下一步为 `C010_IAT_WORLD_JERK_PARTITION_SIGN_CONSTRAINT`，利用整窗与两区域的平方和关系，检验是否有公开绝对误差能排除两个区域同向偏离 GT。

[全部代价与方向](../../logs/c010_IAT_world_jerk_interior_seam_joint_signs_JSON_20261111_v1/world_jerk_amplitude_joint_signs.csv) · [核验与计数](../../logs/c010_IAT_world_jerk_interior_seam_joint_signs_JSON_20261111_v1/iat_world_jerk_interior_seam_joint_signs.json) · [唯一下一步](../../logs/c010_IAT_world_jerk_interior_seam_joint_signs_JSON_20261111_v1/next_single_unit.json)
