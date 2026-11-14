# C-010 v594 · 覆盖五段录制的最少同名退化指标

更新于 2026-11-12。**三组比较均恰需 2 个同名指标，才能覆盖五段固定录制的双种子退化。** AT／I 有 135 种两指标覆盖，其中 38 对只用表情，2 对只用原生手势，6 对只用世界腕部。该结果说明退化分散在不同代价上，同时可以用少量已观测见证解释原否决。

对每个名字，只有同一段录制的两个推理种子均严格变差才计为覆盖。原规则使用 candidate > baseline，容差为零。v593 的三组各 289 个覆盖掩码中，单个名字最多覆盖四段，所以一项不够。对五位掩码的 32 个状态做精确动态规划，再穷举全部无序两指标组合复核最小解及数量。按完整指标名的字典序固定一个见证。[原符号表口径](2026-11-12-c010-results-discussion-draft-v593.md) · [原质量规则](../../utils/c010_auxiliary_bundle_quality_v1.py#L108)

| 比较 | 最少指标 | 两指标覆盖数 | 仅原生手势最少数 | 仅世界腕部最少数 | 仅表情最少数 |
|---|---:|---:|---:|---:|---:|
| I / E9 | 2 | 455 | 2 | 2 | 3 |
| AT / E9 | 2 | 216 | 2 | 2 | 3 |
| AT / I | 2 | 135 | 2 | 2 | 2 |

在 AT／I 中，任何单一域都可以提供两指标见证，因此没有某个域必须出现在所有最小覆盖中。下表的固定见证同时保留其他录制上的收益与种子反向。附表逐对保留同口径记录。

| AT／I 完整代价名 | 双种子退化录制 | 双种子收益录制 | 种子方向相反录制 |
|---|---|---|---|
| native173/amplitude_absolute_error/block/0:10/face_temporal_std_coefficients/mouth_jaw | val_chain_00000 / val_chain_02000 / val_chain_04000 | val_chain_03000 | val_chain_01000 |
| native173/amplitude_absolute_error/block/10:20/face_temporal_std_coefficients/face | val_chain_00000 / val_chain_01000 / val_chain_03000 | val_chain_02000 | val_chain_04000 |

减少的不确定性是固定面板上分散退化所需的最小见证数，以及是否依赖某个动作域。两项覆盖只描述已观测的严格代价方向，原 289 项逐用例保护、三个 REGRESSION_STOP、1115／1039／1268 项退化及全部原收益均沿用。五段、两种子、一次训练日程的结果不能用于估计外部失败概率、确立自然度或协调、识别 FM 训练因果机制。双腕与语音协调和原 neural 最终 RNG/flags 保持既有未知。无新收益或退化观测，未读取封存动作、重跑原质量门、生成、训练、传输或调用研究主机。

唯一下一步为 C010_IAT_TWO_COORDINATE_VETO_MARGIN_SENSITIVITY。用原始代价值检查两指标见证能否抵抗小幅数值变化，求每组比较跨五段双种子的最大可保证退化幅度。

[全部最小两指标覆盖及相反方向](../../logs/c010_IAT_minimum_named_veto_cover_JSON_20261112_v1/minimum_named_veto_cover.csv) · [最小性证明与分域见证](../../logs/c010_IAT_minimum_named_veto_cover_JSON_20261112_v1/iat_minimum_named_veto_cover.json) · [唯一下一步](../../logs/c010_IAT_minimum_named_veto_cover_JSON_20261112_v1/next_single_unit.json)
