# C-010 v498 · 公开 jerk 绝对误差对段内与接缝方向的约束

更新于 2026-11-12。以讨论 v5 和原 I/AT 完整对照为基线，用 v497 的 57 个三阶差分支持。令加权向量 `x=(√(48/57) J段内, √(9/57) J接缝)`，原始整窗 RMS 为 `||x||₂`。预测与参考的向量均在非负象限。以下只讨论各自 RMS 相对 GT 的偏离。

若两区域严格同向，较大的向量可写成较小的 `x+u`，其中 `x≥0`、`u≥m(1,1)`，`m` 为较小的加权区域绝对偏离。由非负性，`||x+u||²≥||x||²+2mΣx+m²≥(||x||+m)²`。所以整窗绝对误差至少为 `m`。反三角不等式还给出上界 `||u||₂`，该上界与区域偏离的方向无关。实际比较对已发布二进制端点的平方使用精确有理数。

60 个误差三元组均满足上界，2 个严格低于同向下界。两项来自同一个固定用例 `val_chain_01000`、种子 4321、左手，分别为 I 和 AT。单位 m/s³。

| 训练臂 | 整窗绝对误差 | 同向下界 | 下界减整窗误差 |
|---|---:|---:|---:|
| I | 11.2758 | 11.7747 | 0.4989 |
| AT | 8.5779 | 14.1136 | 5.5357 |

这两臂各自必有一个区域的原始 jerk RMS 高于 GT，另一个低于 GT。该下界仍无法指出哪个区域更高，也无法判断 I 切换到 AT 后原始 jerk 的变化方向。其余 58 项未触发下界，方向未定。本轮增加了对已测误差可识别性的约束，没有增加动作测量、定位 FM 抖动成因，或改变其它代价及三个 REGRESSION_STOP。自然度、协调和原 neural 最终 RNG/flags 仍未知。

唯一下一步为 `C010_IAT_WORLD_JERK_SHARED_GT_BRANCH_IDENTIFICATION`，在同一个用例加入 E9 和三臂共用 GT 的约束，核对能否进一步识别两个区域的方向。

[全部三元组与平方界](../../logs/c010_IAT_world_jerk_partition_sign_constraint_JSON_20261111_v1/jerk_partition_sign_constraints.csv) · [核验与计数](../../logs/c010_IAT_world_jerk_partition_sign_constraint_JSON_20261111_v1/iat_world_jerk_partition_sign_constraint.json) · [唯一下一步](../../logs/c010_IAT_world_jerk_partition_sign_constraint_JSON_20261111_v1/next_single_unit.json)
