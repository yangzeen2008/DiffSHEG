# C-010 v595 · 两指标退化覆盖对幅度门槛的敏感性

更新于 2026-11-12。**AT／I 的最佳两指标覆盖，在最弱录制上仍保证 +3.9136% 的双种子相对退化。0/135 对严格超过 5% 的独立敏感性门槛，预设假说未成立。** 这一结果排除了两指标覆盖完全由接近零的严格升高支撑的解释，适用范围是当前固定面板。

对同名代价原值 a、b，用 (b−a)/max(a,b) 表示带符号相对变化，两个值都为零时定义为零。正数为退化，负数为收益。每段录制先取每项指标两种子中较小的退化幅度，再从两指标中取较大者。对五段录制取最小，得到这一指标对的保证幅度。在 v594 的 806 对覆盖上用精确分数穷举，所有非覆盖对至少有一段保证幅度非正。5% 专用于此敏感性检查，按较大端点归一化。原逐坐标零容差及原五核心收益判据沿用。[全部严格覆盖](2026-11-12-c010-results-discussion-draft-v594.md) · [原完整判定](2026-11-08-c010-antithetic-full-panel-final-result.md)

| 比较 | 最佳保证幅度 | 严格大于 5% / 原覆盖对 | 恰等于 5% | 最弱录制 |
|---|---:|---:|---:|---|
| I / E9 | +18.7605% | 158 / 455 | 0 | val_chain_02000 |
| AT / E9 | +16.2819% | 73 / 216 | 0 | val_chain_04000 |
| AT / I | +3.9136% | 0 / 135 | 0 | val_chain_03000 |

各组按完整指标名的字典序打破并列。精确分数、全部并列数及逐种子基线与候选原值见附件。

- I / E9。native173/amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/left_arm 与 world_hand_errors/max_pairwise_absolute_GT_error_cm/40:50/LeftHand。
- AT / E9。world_hand_errors/max_pairwise_absolute_GT_error_cm/0:10/RightHand 与 world_hand_errors/pairwise_RMS_absolute_GT_error_cm/50:60/LeftHand。
- AT / I。native173/amplitude_absolute_error/block/10:20/face_temporal_std_coefficients/face 与 native173/face_range_absolute_error/face/max。

| AT／I 录制 | 指标一，种子 1234 / 4321 | 指标二，种子 1234 / 4321 | 该录制保证幅度 |
|---|---:|---:|---:|
| val_chain_00000 | +9.4391% / +21.8226% | +8.6413% / -9.8188% | +9.4391% |
| val_chain_01000 | +64.9813% / +12.2126% | +21.4994% / -12.2419% | +12.2126% |
| val_chain_02000 | -19.3141% / -36.0731% | +11.2902% / +25.6176% | +11.2902% |
| val_chain_03000 | +3.9136% / +4.4609% | -5.2879% / +21.1041% | +3.9136% |
| val_chain_04000 | +0.2628% / -1.6955% | +11.4691% / +10.9246% | +10.9246% |

AT／I 按两指标所属域的最佳保证幅度如下，指标在未覆盖的录制仍可改善。

- expression。+3.9136%。
- expression + native_gesture。+2.7576%。
- expression + world_wrist。+1.3669%。
- native_gesture。+0.8533%。
- native_gesture + world_wrist。+0.8621%。
- world_wrist。+1.3669%。

本轮减少了对否决见证幅度的不确定性。它只复核已发布的物理系数代价，无法确定估计器为何改变这些成本，也不说明在未见录制上的覆盖、自然度或真实协调。三个 REGRESSION_STOP、1115／1039／1268 项严格退化、全部原收益及双腕与语音协调和原 neural 最终 RNG/flags 的未知保留。无新模型收益或退化观测，封存读取、原评分、模型、训练、传输和研究主机调用均为零。

唯一下一步为 C010_IAT_FIXED_SEED_COST_SPREAD_TRANSFER。转查训练方差控制是否伴随同一录制两组推理种子的代价差缩小，并区分种子差和两种子平均代价。

[806 对精确幅度](../../logs/c010_IAT_two_coordinate_veto_margin_sensitivity_JSON_20261112_v1/two_coordinate_veto_margin_sensitivity.csv) · [最优见证及原值](../../logs/c010_IAT_two_coordinate_veto_margin_sensitivity_JSON_20261112_v1/iat_two_coordinate_veto_margin_sensitivity.json) · [唯一下一步](../../logs/c010_IAT_two_coordinate_veto_margin_sensitivity_JSON_20261112_v1/next_single_unit.json)
