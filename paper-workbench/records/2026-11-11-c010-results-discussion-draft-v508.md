# C-010 v508 · 分提交段缩放所需的最小增益跨度

更新于 2026-11-12。沿用 v5 的固定 I/AT 对照和 v503 的已发布段内区间。在假设模型中，每个提交段的预测加速度等于该段参考加速度乘一个固定正增益。于是各段自身的 Q 保持不变，总段内 Q 的变化只能来自参考加速度能量权重被增益平方重新加权。零能量段不影响混合。

令 `zᵣ=Qᵣ/4∈[0,1]`，`pᵣ` 为参考加速度能量权重，`gᵣ` 为段增益。预测的 Q/4 的赔率为 `Σpᵣgᵣ²zᵣ / Σpᵣgᵣ²(1−zᵣ)`。分子至多乘最大增益平方，分母至少乘最小增益平方。因此预测赔率除以参考赔率至多为 `(g最大/g最小)²`。反向也给出对称必要约束。用精确区间端点核验此界，严格比较所需增益比的平方与 4。

| 比较 | 所需最大／最小增益严格超过 2 | 逐例下界范围 |
|---|---:|---:|
| I 相对 GT | 10/20 | 1.186–2.796 |
| AT 相对 GT | **11/20** | 1.182–2.761 |

AT 达到预设的至少一半。超过 2 倍的 11 个用例都存在 AT 相对 I 的同手幅度块退化。其余用例的界未超过 2，实际所需跨度仍可能更大。该结论约束这种增益模型成立所需的条件，现有证据没有表明原轨迹真的采用分段缩放，也没有定位 FM 产生段内抖动的原因。

本轮未新增动作质量测量。原三个 REGRESSION_STOP、全部姿态、表情、幅度成本、自然度、协调和原 neural 最终 RNG/flags 的未知保留。

唯一下一步为 `C010_WORLD_WRIST_COMMITWISE_GAIN_STRADDLE_BOUND`，加入真实加速度能量比，检验上述假设是否要求同一用例中同时存在相对参考放大和衰减的提交段。

[逐例增益跨度下界](../../logs/c010_world_wrist_commitwise_gain_contrast_bound_JSON_20261111_v1/commitwise_gain_contrast_bounds.csv) · [证据与原成本](../../logs/c010_world_wrist_commitwise_gain_contrast_bound_JSON_20261111_v1/world_wrist_commitwise_gain_contrast_bound.json) · [唯一下一步](../../logs/c010_world_wrist_commitwise_gain_contrast_bound_JSON_20261111_v1/next_single_unit.json)
