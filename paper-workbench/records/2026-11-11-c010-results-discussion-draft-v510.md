# C-010 v510 · 段内相邻加速度内积的符号

更新于 2026-11-12。沿用 v5 的匹配 I/AT 和 v503 的区间。四个提交段的 52 个非跨接缝加速度节点共有 48 条相邻边和八个不同端点。令 `E` 为全部节点加速度平方和，`B` 为八个端点的平方和，`C` 为段内相邻向量内积的总和。按边展开平方差，端点出现一次，其余出现两次，故 `QE=2E−B−2C`。由 `0≤B≤E` 得 `(1−Q)/2≤C/E≤1−Q/2`。同时保留 `|C/E|≤1` 的通用界。

| 相对参考 | 两个符号均确定且相反 | 仅预测负可证 | 仅参考正可证 | 两项均未证 |
|---|---:|---:|---:|---:|
| I | 9 | 4 | 5 | 2 |
| AT | 9 | 4 | 5 | 2 |

AT 有 **9/20** 个用例能确定预测内积总和为负、参考为正，低于预设半数。另有 4 个仅能确定 AT 负，5 个仅能确定参考正。I 也有 9 个双符号证书，其中 8 个和 AT 是同一用例。AT 的九个双符号用例均有 AT 相对 I 的同手幅度块退化。

本轮从已发布标量确定了部分用例的整体相邻时间对齐方向。符号针对段内相邻加速度的内积总和，无法据此数出单次反转或定位具体帧，也未识别 FM 产生抖动的原因。原三个 REGRESSION_STOP、完整姿态、幅度与表情成本、自然度、协调及原 neural 最终 RNG/flags 的未知保留。没有新增动作测量。

唯一下一步为 `C010_WORLD_WRIST_SEAM_ENDPOINT_ENERGY_DOT_BOUND`，用接缝处已发布的加速度和 jerk 能量给端点能量加界，检验能否新增符号证书。

[逐例内积界](../../logs/c010_world_wrist_adjacent_acceleration_dot_sign_JSON_20261111_v1/adjacent_acceleration_dot_bounds.csv) · [证据与原成本](../../logs/c010_world_wrist_adjacent_acceleration_dot_sign_JSON_20261111_v1/world_wrist_adjacent_acceleration_dot_sign.json) · [唯一下一步](../../logs/c010_world_wrist_adjacent_acceleration_dot_sign_JSON_20261111_v1/next_single_unit.json)
