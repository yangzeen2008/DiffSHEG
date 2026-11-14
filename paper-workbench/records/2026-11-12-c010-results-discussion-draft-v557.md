# C-010 v557 · 段内口颌导数误差的模长项与配对余项

更新于 2026-11-12。**AT 相对 I 的 10 个录制×种子组合中，3 个至少有一阶段内口颌误差退化，且配对余项增量为正、超过模长差项增量，未达到预设的 5/10 门槛。**

使用已发布的同支持预测能量 P、真值能量 T 和原生导数平方误差 D。配对内积 C=(P+T−D)/2，模长差项 R=P+T−2√(PT)，配对余项 A=D−R。每对真值能量完全相同。720 次轨道级代价核对中，720 次旧归因表与 v5 配对表十进制值完全相等，其余若有差异须在 64×2⁻⁵² 相对容差内并纳入区间。平方根以有理数夹在间距 10⁻³⁶ 的相邻网格点之间，严格判定用向外区间。不确定的符号或主导关系单列。

| 口颌比较 | 阶次 | 段内改善 / 退化 | 退化中余项 / 模长项 / 等量主导 | 改善中余项 / 模长项主导 | 有不确定比较 |
|---|---:|---:|---:|---:|---:|
| I / E9 | 1 | 8 / 2 | 1 / 1 / 0 | 5 / 3 | 0 |
| I / E9 | 2 | 5 / 5 | 4 / 1 / 0 | 5 / 0 | 0 |
| I / E9 | 3 | 5 / 5 | 5 / 0 / 0 | 5 / 0 | 0 |
| AT / E9 | 1 | 8 / 2 | 1 / 1 / 0 | 5 / 3 | 0 |
| AT / E9 | 2 | 7 / 3 | 2 / 1 / 0 | 5 / 2 | 0 |
| AT / E9 | 3 | 5 / 5 | 5 / 0 / 0 | 5 / 0 | 0 |
| AT / I | 1 | 8 / 2 | 2 / 0 / 0 | 8 / 0 | 0 |
| AT / I | 2 | 7 / 3 | 3 / 0 / 0 | 7 / 0 | 0 |
| AT / I | 3 | 6 / 4 | 3 / 1 / 0 | 5 / 1 | 0 |

完整表保留 90 项口颌配对变动和 270 项全表情、左右臂同支持对照。两个分量分别以原导数量纲记录。同向变化和相互抵消都保留。这里的余项含配对方向、时间对应和模长乘积，不能只解释为时序误差或声画不同步。该分解比较两个已测输出的数学关系，不能确定训练中介或 FM 段内抖动根因。

讨论 v5 的全部原成本、三条 REGRESSION_STOP、真实自然度、语音协调、历史 producer 认证和原 neural 最终 RNG/flags 边界保留。未读取封存数据、波形或动作，研究主机、原指标重算、模型、训练及研究数据传输均为零。

唯一下一步为 C010_IAT_MOUTH_SHARED_GAIN_INTERIOR_FEASIBILITY_BOUND。在已发布的同一导数能量上，核验单个共享非负幅度系数能否同时使三个段内口颌误差回到 I 水平。只判定这一解析类的可行边界。

[360 个配对分解](../../logs/c010_IAT_mouth_interior_derivative_residual_change_decomposition_JSON_20261112_v1/mouth_interior_derivative_residual_change_decomposition.csv) · [逐阶计数与数值判据](../../logs/c010_IAT_mouth_interior_derivative_residual_change_decomposition_JSON_20261112_v1/iat_mouth_interior_derivative_residual_change_decomposition.json) · [唯一下一步](../../logs/c010_IAT_mouth_interior_derivative_residual_change_decomposition_JSON_20261112_v1/next_single_unit.json)
