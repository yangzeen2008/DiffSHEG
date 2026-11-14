# C-010 v503 · 去掉提交接缝后，手部加速度变化仍高于参考

更新于 2026-11-12。沿用讨论 v5 的匹配 I/AT 结果和 v501、v502 的已核验区间。按原提交边界 30、40、50，把非跨接缝二阶差分分到四段，各有 28、8、8、8 项，共 52 项。非跨接缝三阶差分恰好是各段内相邻二阶差分的差，共 48 项。计算 `Q段内=(48/52)·Δt²·(J段内/A段内)²`，保留 20 个用例的原单位幅度成本。

| 比较 | 段内 Q 较高 | 较低 | 差值区间的面板范围 |
|---|---:|---:|---|
| AT 相对参考 | 20 | 0 | +0.3164 至 +1.7517 |
| I 相对参考 | 20 | 0 | +0.3238 至 +1.7587 |
| AT 相对 I | 10 | 10 | -0.0959 至 +0.0669 |

AT 的 **20/20** 个用例去掉接缝后仍高于参考，超过预设半数。与 I 相比，AT 的段内 Q 有 10 个下降、10 个上升。下降的 10 个中，9 个仍有同手幅度块退化。整窗和段内的 AT−I 变化方向在 9 个用例中相反。唯一在段内 Q 下降时六个幅度块均未退化的是 `val_chain_03000`、种子 1234、右手。该例的整窗 Q 上升。

本轮排除了“归一化变化偏高只存在于跨提交接缝的差分”这一解释。它没有识别模型产生段内偏高的原因，也没有估计修改接缝本身会带来什么。证据限于一个固定训练日程和既有用例，未新增动作质量观测。原全成本、三个 REGRESSION_STOP、自然度、协调和原 neural 最终 RNG/flags 的未知均保留。

唯一下一步为 `C010_IAT_WORLD_WRIST_ROUGHNESS_EXCESS_PARTITION`，量化整窗超额中由段内超额、加速度权重差和接缝差分组成的各项。

[全部段内区间](../../logs/c010_IAT_world_wrist_roughness_without_commit_seams_JSON_20261111_v1/interior_wrist_acceleration_roughness.csv) · [支持与原幅度成本](../../logs/c010_IAT_world_wrist_roughness_without_commit_seams_JSON_20261111_v1/iat_world_wrist_roughness_without_commit_seams.json) · [唯一下一步](../../logs/c010_IAT_world_wrist_roughness_without_commit_seams_JSON_20261111_v1/next_single_unit.json)
