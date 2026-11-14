# C-010 v502 · 整窗归一化加速度变化与参考的差距

更新于 2026-11-12。沿用讨论 v5 和原 I/AT 匹配日程。用 v501 的加速度区间和 v500 已保留的唯一 jerk 分支，对 20 个发布用例各复核一次，未重新搜索符号分支。对于 15 Hz 整窗，58 个加速度样本的相邻差有 57 项，`Q=Σ‖a[t+1]−a[t]‖²/Σ‖a[t]‖²=(57/58)·Δt²·(J/A)²`。用精确有理区间比较 Q 及其到共用参考的距离。逐臂区间直接相减时，17 个用例中有两例的差值区间含零。先在同阶差值中相消共用参考，再计算两种比值，确定了这两例的方向。

| 17 个原始段内 jerk 下降用例 | 数量 | 有同手幅度块退化 | AT−I 的 Q 差值范围 |
|---|---:|---:|---|
| Q 下降且更接近参考 | 9 | 9 | -0.107576 至 -0.000838 |
| Q 上升且更远离参考 | 8 | 7 | +0.000442 至 +0.042120 |

**9/17** 达到双条件，刚达到预设半数，另 8 个朝相反方向变化。在全部 20 个用例中，I 与 AT 的整窗 Q 均高于各自参考。9 个 Q 下降且更接近参考的用例均有至少一个同手 10 帧幅度块退化。

本轮区分了原始段内 jerk 下降与整窗加速度相邻变化相对其能量的改善。Q 是有限窗统计，当前结果不能区分接缝、段内贡献或定位频带，也不能证明自然度、协调或 FM 抖动成因。全姿态、幅度和表情代价、三个 REGRESSION_STOP 与原 neural 最终 RNG/flags 的未知保留，新增动作测量为零。

唯一下一步为 `C010_IAT_WORLD_WRIST_ROUGHNESS_WITHOUT_COMMIT_SEAMS`，去掉所有跨真实提交接缝的差分，检验 AT 高于参考的归一化加速度变化是否仍然存在。

[完整 20 个用例](../../logs/c010_IAT_world_wrist_acceleration_roughness_gt_JSON_20261111_v1/full_wrist_acceleration_roughness.csv) · [区间与核验](../../logs/c010_IAT_world_wrist_acceleration_roughness_gt_JSON_20261111_v1/iat_world_wrist_acceleration_roughness_gt.json) · [唯一下一步](../../logs/c010_IAT_world_wrist_acceleration_roughness_gt_JSON_20261111_v1/next_single_unit.json)
