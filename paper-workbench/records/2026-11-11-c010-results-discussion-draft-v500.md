# C-010 v500 · 共享参考下的手部段内 jerk 方向

更新于 2026-11-12。按 v499 冻结方法对其余 19 个已发布的录制×种子×手侧用例复用同一求解器。每例使用 E9、I、AT 的九个绝对误差，按真实提交接缝分割，误差盒为每项 ±1e−8 m/s³。每例枚举 512 个符号分支，共 9,728 个。19 个均只留一个有数值见证的分支，原始段内 AT−I 符号都可确定，达到预设半数。已核验的 v499 用例直接并入。

| 原始段内 jerk AT−I | 相对 GT 的误差 AT−I | 用例数 | 其中有幅度块退化 |
|---|---|---:|---:|
| 下降 | 减小 | 16 | 15 |
| 下降 | 增大 | 1 | 1 |
| 上升 | 增大 | 3 | 3 |

20 个组合中，AT 原始段内 jerk RMS 下降 17 个、上升 3 个。下降的 17 个中有 16 个也更接近参考，1 个因低于参考继续下降而误差增大。17 个下降用例中 16 个仍有至少一个同手的 10 帧幅度块退化。即使限定为原始 jerk 下降且误差减小，15/16 仍有幅度块退化。

本轮确定原面板里“jerk 下降但更偏离参考”属于具体可证实的例外，且大多数原始 jerk 下降与段内误差减小同现。因果范围限于原一次固定训练日程下 I/AT 的有限终点差。RMS 无法揭示原始时间结构、抖动成因或幅度失配方向，本轮未增加动作质量观测。原三个 REGRESSION_STOP、完整姿态和表情代价、自然度、协调及原 neural 最终 RNG/flags 的未知均保留。

唯一下一步为 `C010_IAT_WORLD_WRIST_UNIFORM_SCALE_NULL`，核对同一世界坐标手部的加速度和 jerk 变化是否能用一个统一幅度缩放解释。

[全部新增分支](../../logs/c010_IAT_world_jerk_shared_gt_panel_extension_JSON_20261111_v1/panel_shared_gt_branches.csv) · [20 个用例与误差盒](../../logs/c010_IAT_world_jerk_shared_gt_panel_extension_JSON_20261111_v1/iat_world_jerk_shared_gt_panel_extension.json) · [唯一下一步](../../logs/c010_IAT_world_jerk_shared_gt_panel_extension_JSON_20261111_v1/next_single_unit.json)
