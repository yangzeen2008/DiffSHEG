# C-010 v522 · 全局相似拟合后仍必须保留的腕部位置误差

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。使用 v521 冻结的同范围最大距离误差 M、两两距离 RMS 幅度误差 R 及 10⁻⁸ cm 的区间扩展，覆盖五段录制、两个种子、双手的 20 个键。每键六个 10 帧块及一个 60 帧整窗。假想拟合允许任意一个固定正比例、正交变换和平移，按原帧对齐。

令 e 为预测减任一拟合轨迹的位置残差。对 n 帧，R 对中心化 RMS(e) 的 Lipschitz 上界为 √(2n/(n−1))，M 的上界为 √(2n)。前者用帧对差分 RMS 恒等式，后者用单对残差距离不超过 √2 倍残差向量范数。v521 同范围违反量分别除以两项相应常数和的保守有理数上界，得到每个范围的位置误差下界。六个互不重叠块以 RMS 汇总，再与整窗下界取大值。采用精确有理数平方判定，60 个臂与键的下界均不超过已发布的未拟合位置 RMS。

| 臂 | 正下界 | 正下界范围，cm | 严格超过 0.10 cm |
|---|---:|---:|---:|
| E9 | 14/20 | 0.004–0.262 | 4/20 |
| I | 11/20 | 0.002–0.249 | 3/20 |
| AT | 9/20 | 0.008–0.247 | 2/20 |

**AT 有 2/20 个用例超过预设 0.10 cm，** 至少 10 个的假说被否证。证据量化了全局相似拟合之后仍需存在的最小位置残差。实际拟合残差可能更大，变化方向、具体帧和内部 FM 成因仍未知。v521 的整窗与分块次要判定保留为原结论。

在相同的 140 个已发布帧范围中，AT 相对 I 的 R 改善 / 退化 / 持平为 81 / 59 / 0，M 为 85 / 55 / 0。相对 E9，R 为 62 / 78 / 0，M 为 68 / 72 / 0。完整 289 项成本和三个 REGRESSION_STOP 保留。范围限于既有固定根 FK 首窗，原 neural 最终 RNG/flags、自然度及语音协调仍未知。模型调用、训练、远程计算和传输均为零。

唯一下一步为 C010_IAT_COMMIT_TRANSLATION_AMPLITUDE_SEAM_JERK_COST。检验只平移实际提交块来校正整窗幅度、同时保持块内运动时，接缝 jerk 误差是否必然退化。

[逐例相似拟合残差下界](../../logs/c010_IAT_wrist_amplitude_nonsimilar_residual_bound_JSON_20261111_v1/wrist_amplitude_nonsimilar_residual_bound.csv) · [证据与完整成本](../../logs/c010_IAT_wrist_amplitude_nonsimilar_residual_bound_JSON_20261111_v1/iat_wrist_amplitude_nonsimilar_residual_bound.json) · [唯一下一步](../../logs/c010_IAT_wrist_amplitude_nonsimilar_residual_bound_JSON_20261111_v1/next_single_unit.json)
