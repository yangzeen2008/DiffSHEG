# C-010 v501 · 世界坐标手部的统一缩放检验

更新于 2026-11-12。沿用讨论 v5 和原 I/AT 匹配对照，用共用 GT 和每项 ±1e−8 m/s² 的误差盒核对 20 个已发布手部用例。二阶差分有 58 个，段内 52 个、接缝 6 个。每例保留 512 个分支，20/20 可给出原始段内加速度的正值比值区间。jerk 比值使用 v500 已核验的区间。

若同一手的全部位置满足 `p_AT(t)=c·p_I(t)+b`，其中 `c>0` 且 `b` 为常向量，二阶与三阶差分的任一固定支持上的 RMS 都乘同一 `c`。所以 AT/I 加速度与 jerk 比值区间必须相交。v500 的 17 个原始段内 jerk 下降用例中，**17/17** 的区间不相交，达到预设半数。其中 16 个仍有至少一个同手 10 帧幅度块退化。

| 比值区间比较 | 用例 | 有幅度块退化 | jerk 比值减加速度比值的范围 |
|---|---:|---:|---|
| JERK_RATIO_BELOW | 8 | 7 | -0.023216 至 -0.000937 |
| JERK_RATIO_ABOVE | 9 | 9 | +0.001188 至 +0.017065 |
| OVERLAP | 0 | 0 | — |
| UNKNOWN | 0 | 0 | — |

该结果缩小了“仅由整个手部轨迹统一缩小解释段内 jerk 变化”的适用范围。两个阶次各自沿用原支持，零阶位置、时间结构、各方向成分以及 FM 产生变化的机制仍未识别。证据限于一个匹配训练日程和已发布标量，没有新增动作质量测量。原完整代价、三个 REGRESSION_STOP、自然度、协调和原 neural 最终 RNG/flags 的未知保留。

唯一下一步为 `C010_IAT_WORLD_WRIST_ACCELERATION_ROUGHNESS_GT`，用连续整窗差分检验归一化的相邻加速度变化是否降低，并同时更接近参考。

[全部加速度符号分支](../../logs/c010_IAT_world_wrist_uniform_scale_null_JSON_20261111_v1/acceleration_shared_gt_branches.csv) · [原始区间与判决](../../logs/c010_IAT_world_wrist_uniform_scale_null_JSON_20261111_v1/iat_world_wrist_uniform_scale_null.json) · [唯一下一步](../../logs/c010_IAT_world_wrist_uniform_scale_null_JSON_20261111_v1/next_single_unit.json)
