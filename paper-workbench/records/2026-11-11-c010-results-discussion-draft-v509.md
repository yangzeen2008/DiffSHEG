# C-010 v509 · 分段缩放的放大与衰减约束

更新于 2026-11-12。沿用讨论 v5 和原固定 I/AT 比较。使用 v501、v502 的原始加速度及 jerk RMS 区间，以及 v503 的段内 Q。若四个提交段各自只乘固定正增益，则以参考加速度能量加权的增益平方均值为总能量比 `μ`。分子权重换成各段 Q 倍能量时，增益平方的加权平均变为 `μQ预测/Q参考=(J预测/J参考)²`，故最大增益平方至少为此。用各段 `4−Q` 加权则得最小增益平方至多为 `μ(4−Q预测)/(4−Q参考)`。逐例以精确有理区间核验，并用原始能量表达式交叉约束。

| 相对 GT | 至少一段必须放大 | 至少一段必须衰减 | 同一用例两者皆须 |
|---|---:|---:|---:|
| I | 19 | 6 | 5 |
| AT | 19 | 7 | 6 |

AT 的 **6/20** 个用例同时要求放大与衰减，低于预设半数。19 个用例排除所有提交段都不放大的解释，7 个排除所有提交段都不衰减的解释。两种要求同现的 6 个用例均有 AT 相对 I 的同手幅度块退化。

本轮缩小了分段缩放假说可容许的增益范围。未过界的用例仍可能存在放大或衰减，过界也不能证明真实轨迹可由这样的模型生成。整窗位置、幅度、表情与原质量门的取舍依旧。原三个 REGRESSION_STOP、完整成本、自然度、协调及原 neural 最终 RNG/flags 的未知保留。没有新增动作测量。

唯一下一步为 `C010_WORLD_WRIST_ADJACENT_ACCELERATION_DOT_SIGN`，用段内 Q 约束同一提交段内相邻加速度内积总和的符号。

[逐例上下界](../../logs/c010_world_wrist_commitwise_gain_straddle_bound_JSON_20261111_v1/commitwise_gain_straddle_bounds.csv) · [证据与原成本](../../logs/c010_world_wrist_commitwise_gain_straddle_bound_JSON_20261111_v1/world_wrist_commitwise_gain_straddle_bound.json) · [唯一下一步](../../logs/c010_world_wrist_commitwise_gain_straddle_bound_JSON_20261111_v1/next_single_unit.json)
