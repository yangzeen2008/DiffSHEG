# C-010 v507 · 统一缩放后仍存在的手部加速度残差

更新于 2026-11-12。沿用讨论 v5 的 I/AT 匹配日程和 v503 的已核验区间。在四段不跨提交接缝的 52 个加速度节点上，令 `u,v` 为归一化预测与参考加速度向量，`D` 为 48 条相邻差分，`L=DᵀD`。由 `Σ‖zᵢ−zⱼ‖²≤2Σ(‖zᵢ‖²+‖zⱼ‖²)≤4‖z‖²` 得 `0≤L≤4I`，所以 `Q=uᵀLu`。

投影矩阵差 `uuᵀ−vvᵀ` 的两个非零候选特征值为 `±√(1−(uᵀv)²)`。因此 `|Q预测−Q参考|≤4√(1−(uᵀv)²)`。根号项等于允许任意实数缩放参考时，最佳加速度残差除以预测范数；只允许正缩放也适用同一下界。逐例取 Q 差值区间距零的最小值再除以四。

| 比较 | 残差下界严格超过预测范数 1/4 | 20 例下界范围 |
|---|---:|---:|
| I 相对 GT | 14/20 | 8.09%–43.96% |
| AT 相对 GT | **14/20** | 7.91%–43.79% |

两臂跨过阈值的是同一批 14 个用例。它们全部仍有至少一个同手 10 帧幅度块在 AT 相对 I 时退化。其余六例只说明现有下界未超过阈值，实际残差可能更大。

本轮量化了统一缩放解释不了的加速度差。现有标量不给出实际夹角、误差的时空位置或 FM 产生失配的原因。全姿态、表情、幅度成本、三个 REGRESSION_STOP、自然度、协调和原 neural 最终 RNG/flags 的未知均保留。没有新增动作测量。

唯一下一步为 `C010_WORLD_WRIST_COMMITWISE_GAIN_CONTRAST_BOUND`，放宽到四个提交段各有固定增益，计算这一解释需要的最小增益跨度。

[逐例残差下界](../../logs/c010_world_wrist_scale_adjusted_acceleration_residual_bound_JSON_20261111_v1/scale_adjusted_acceleration_residual_bounds.csv) · [证据与幅度成本](../../logs/c010_world_wrist_scale_adjusted_acceleration_residual_bound_JSON_20261111_v1/world_wrist_scale_adjusted_acceleration_residual_bound.json) · [唯一下一步](../../logs/c010_world_wrist_scale_adjusted_acceleration_residual_bound_JSON_20261111_v1/next_single_unit.json)
