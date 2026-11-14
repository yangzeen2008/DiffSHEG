# C-010 v504 · 手部整窗归一化变化超额的分解

更新于 2026-11-12。沿用讨论 v5 的原匹配 I/AT 日程和 v501–v503 的有理区间。每个整窗用 `Q全=w·Q段内+S`，其中 `w=52A段内²/(58A全²)`，`S=9Δt²J接缝²/(58A全²)`。20 个用例的 I、AT 和参考均核对了区间一致性。

对每个训练臂相对 GT 的整窗超额，用两者平均权重乘段内 Q 差，平均段内 Q 乘权重差，再加接缝项差。三个项之和与整窗超额一致。分解对交换比较双方对称。判定是否超过一半使用两倍段内项减整窗超额的精确有理区间。

| 相对 GT | 段内项超一半 | 低于一半 | 未定 | 超一半且有幅度块退化 | 段内项占比范围 |
|---|---:|---:|---:|---:|---:|
| I | 13 | 6 | 1 | 13 | +0.3624 至 +0.7421 |
| AT | 14 | 6 | 0 | 14 | +0.3652 至 +0.7308 |

AT 有 **14/20** 个段内项严格超过一半，达到预设的半数用例门槛。AT 的权重差项有 20/20 为负，范围 -0.9777 至 -0.0842。接缝项差有 20/20 为正，范围 +0.3513 至 +2.1806。整窗超额中段内与接缝项可同时为正，权重差可抵消部分超额。

本轮确定段内超额在多数用例的整窗统计中占一半以上，同时保留接缝和权重的贡献。这些是原已测标量的分解，无法估计修改任一区域会怎样改变另一项或整个生成轨迹。全幅度、姿态、表情代价和三个 REGRESSION_STOP 沿用。自然度、协调和原 neural 最终 RNG/flags 仍未知。本轮未新增动作测量。

唯一下一步为 `C010_WORLD_WRIST_ROUGHNESS_AMPLITUDE_TANGENT_CONTROL`，用固定合成轨迹检验能否降低段内 Q 的一阶变化，同时保留幅度、接缝和手部位置误差的一阶约束。

[逐例分解与区间](../../logs/c010_IAT_world_wrist_roughness_excess_partition_JSON_20261111_v1/full_roughness_excess_partition.csv) · [证据与原代价](../../logs/c010_IAT_world_wrist_roughness_excess_partition_JSON_20261111_v1/iat_world_wrist_roughness_excess_partition.json) · [唯一下一步](../../logs/c010_IAT_world_wrist_roughness_excess_partition_JSON_20261111_v1/next_single_unit.json)
