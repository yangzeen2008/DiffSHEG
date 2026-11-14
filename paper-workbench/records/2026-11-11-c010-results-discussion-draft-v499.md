# C-010 v499 · 同一参考约束下识别固定左手 jerk 方向

更新于 2026-11-12。固定用例 `val_chain_01000`、种子 4321、左手。沿用原匹配 I/AT 对照和 v5，只用 E9、I、AT 的整窗、段内、接缝九个已发布绝对误差。以段内和接缝权重 48/57、9/57 约束三臂共用一组参考 RMS。每项公开误差允许独立变化 ±1e−8 m/s³。

对每个符号分支，令 `u,v,F` 为参考段内、接缝、整窗 RMS，`dᵢ,dₛ,h` 为带符号预测减参考。平方后有 `2wᵢdᵢu+2wₛdₛv−2hF=h²−wᵢdᵢ²−wₛdₛ²`。枚举 512 个分支。384 个被 v498 区域下界排除，111 个违反非负性，16 个与共享参考的平方和不相容。三类排除都在所设误差盒上核验。区域下界筛选后，128 个分支的线性系统均非奇异。唯一保留分支的矩阵无穷范数条件数为 1648.45，九项重建残差的最大上界为 5.34e-14 m/s³。

| 臂 | 段内原始 jerk RMS | 接缝原始 jerk RMS | 段内相对 GT | 接缝相对 GT |
|---|---:|---:|---|---|
| E9 | 84.4438 | 159.7751 | 高 | 高 |
| I | 54.0009 | 135.2448 | 低 | 高 |
| AT | 51.4522 | 131.4251 | 低 | 高 |

参考段内、接缝约为 66.8321、19.6635 m/s³。AT 相对 I 的原始段内 RMS 下降 2.5487 m/s³，但两臂都低于参考，故段内误差增加。接缝原始 RMS 下降 3.8198 m/s³，两臂都高于参考，故接缝误差减少。该例整窗原始 RMS 和绝对误差也下降约 2.6980 m/s³。

本轮把“原始 jerk 降低”和“jerk 更接近参考”在同一真实评估用例中区分开。结论依赖共享参考、原支持分割和显式误差盒，限于一个用例和一次训练日程。没有新增生成或质量观测，也无法定位 FM 抖动成因。原三个 REGRESSION_STOP、全成本、自然度、协调及原 neural 最终 RNG/flags 的未知保留。

唯一下一步为 `C010_IAT_WORLD_JERK_SHARED_GT_PANEL_EXTENSION`，用同一求解器核对另外 19 个已发布用例，记录能识别的方向、对参考的接近程度和对应幅度代价。

[完整 512 分支](../../logs/c010_IAT_world_jerk_shared_gt_branch_identification_JSON_20261111_v1/shared_gt_sign_branches.csv) · [证据与误差盒](../../logs/c010_IAT_world_jerk_shared_gt_branch_identification_JSON_20261111_v1/iat_world_jerk_shared_gt_branch_identification.json) · [唯一下一步](../../logs/c010_IAT_world_jerk_shared_gt_branch_identification_JSON_20261111_v1/next_single_unit.json)
