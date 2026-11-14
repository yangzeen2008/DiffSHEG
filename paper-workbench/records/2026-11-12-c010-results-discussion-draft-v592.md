# C-010 v592 · 删去任一录制后的原逐坐标退化证据

更新于 2026-11-12。**三组比较各删去五段录制中的任意一段及其两组种子，15/15 个四录制子集仍保留严格退化坐标。最少为 798/2312 项，同时保留 1514 项收益。** 原面板的逐坐标退化证据不依赖单段录制。

逐一复核 8670 项已发布标量。原源码使用严格的 candidate > baseline 判退化，容差为零。严格小于为逐坐标收益，等于为持平。8 个配对用例保留 2312 个原坐标及原单位。CSV 记录的标记、二进制浮点比较和精确十进制顺序全部一致。三组完整面板的退化数仍为 1115、1039、1268，18 个命名代价组的三组完整计数也逐项与原发布一致。[原质量规则](../../utils/c010_auxiliary_bundle_quality_v1.py#L108) · [原完整结果](2026-11-08-c010-antithetic-full-panel-final-result.md)

| 比较 | 删去录制 | 保留退化 | 保留收益 | 持平 | 表情命名退化 | 世界腕部退化 |
|---|---|---:|---:|---:|---:|---:|
| I / E9 | val_chain_00000 | 873 | 1439 | 0 | 211 | 195 |
| I / E9 | val_chain_01000 | 958 | 1354 | 0 | 211 | 212 |
| I / E9 | val_chain_02000 | 874 | 1438 | 0 | 194 | 205 |
| I / E9 | val_chain_03000 | 885 | 1427 | 0 | 210 | 198 |
| I / E9 | val_chain_04000 | 870 | 1442 | 0 | 226 | 194 |
| AT / E9 | val_chain_00000 | 798 | 1514 | 0 | 207 | 165 |
| AT / E9 | val_chain_01000 | 880 | 1432 | 0 | 203 | 178 |
| AT / E9 | val_chain_02000 | 810 | 1502 | 0 | 188 | 177 |
| AT / E9 | val_chain_03000 | 870 | 1442 | 0 | 214 | 185 |
| AT / E9 | val_chain_04000 | 798 | 1514 | 0 | 216 | 163 |
| AT / I | val_chain_00000 | 915 | 1397 | 0 | 325 | 145 |
| AT / I | val_chain_01000 | 995 | 1317 | 0 | 348 | 138 |
| AT / I | val_chain_02000 | 1004 | 1308 | 0 | 344 | 147 |
| AT / I | val_chain_03000 | 1158 | 1154 | 0 | 361 | 166 |
| AT / I | val_chain_04000 | 1000 | 1312 | 0 | 346 | 132 |

- I / E9 的最少退化组合删去 val_chain_04000，保留 870 个退化和 1442 个收益。其余录制中退化最少的是 val_chain_01000（157 项），退化最少的命名代价组是 world_hand_errors/jerk_RMS_absolute_GT_error_m_s3（5 项）。
- AT / E9 的最少退化组合删去 val_chain_00000，保留 798 个退化和 1514 个收益。其余录制中退化最少的是 val_chain_01000（159 项），退化最少的命名代价组是 world_hand_errors/jerk_RMS_absolute_GT_error_m_s3（5 项）。
- AT / E9 的最少退化组合删去 val_chain_04000，保留 798 个退化和 1514 个收益。其余录制中退化最少的是 val_chain_01000（159 项），退化最少的命名代价组是 world_hand_errors/jerk_RMS_absolute_GT_error_m_s3（2 项）。
- AT / I 的最少退化组合删去 val_chain_00000，保留 915 个退化和 1397 个收益。其余录制中退化最少的是 val_chain_03000（110 项），退化最少的命名代价组是 world_hand_errors/jerk_RMS_absolute_GT_error_m_s3;world_hand_errors/position_RMS_error_cm（12 项）。

所有保留的录制至少有 110 个退化坐标，各种子用例至少有 48 个。出现无退化的命名组情况为 无。附表保留逐录制、逐种子和 18 个代价组的计数及严格退化见证。各坐标相关，计数不能代替严重度或失败概率。

原消费者要求十个配对用例及完整的五项核心收益检查。本轮只审计保留坐标的严格否决条件，八用例子集未运行原消费者。完整面板五核心收益和退化、三个 REGRESSION_STOP、讨论 v5 全部代价和原 neural 最终 RNG/flags 维持。结果限于已发布的五段固定录制和一次训练日程，无法估计新录制泛化或识别估计器影响姿态、幅度、自然度或协调的机制。无封存读取、生成、原评分、训练、研究主机或数据传输。

唯一下一步为 C010_IAT_REPEATED_NAMED_COST_COORDINATE_SCREEN。在原固定面板上区分反复出现的同名代价退化与仅在个别录制出现的退化，同时保存相同口径的持续收益。

[15 个删一结果](../../logs/c010_IAT_leave_one_recording_veto_robustness_JSON_20261112_v1/leave_one_recording_veto_robustness.csv) · [逐录制、逐种子及各组计数](../../logs/c010_IAT_leave_one_recording_veto_robustness_JSON_20261112_v1/iat_leave_one_recording_veto_robustness.json) · [唯一下一步](../../logs/c010_IAT_leave_one_recording_veto_robustness_JSON_20261112_v1/next_single_unit.json)
