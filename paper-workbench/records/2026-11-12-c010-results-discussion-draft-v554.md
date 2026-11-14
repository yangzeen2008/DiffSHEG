# C-010 v554 · 表情导数固定风险与自由生成口颌误差

更新于 2026-11-12。**AT 相对 I 的三项开发集表情导数固定风险均下降。同一组公开的自由生成用例中，8/20 个时段的口颌一至三阶误差同时退化，达到联合假说的预设门槛。**

固定风险表有三组配对、两个数据划分，每个划分保存原九项、原九项总风险和仅供报表的四项总风险。以下仅列 AT / I 的三个表情导数分量及原九项总风险，百分比沿用原表。固定风险在有界输入状态和原风险定义上聚合。开发集表情一阶风险虽有聚合收益，原表没有标记所有来源均下降。

| 固定风险项 | 训练集变化 | 开发集变化 | 开发集所有来源下降 |
|---|---:|---:|---|
| loss_expression_vel | -0.3430% | -0.5282% | 否 |
| loss_expression_acc | -0.4761% | -0.6900% | 是 |
| loss_expression_jerk | -0.6253% | -0.8032% | 是 |
| original_nine_total | -0.7969% | -0.6002% | 是 |

自由生成按五段录制、两种子、首段和续段各 30 帧保留 20 个时段。下表各阶为改善 / 退化 / 持平，最后一列是同一时段三个阶次全改善 / 全退化。逐项表还保留 I / E9 与 AT / E9 两个对照。两个数据源按配方配对，未把固定风险样本与自由生成时段逐例对应。

| AT / I 表情组 | 一阶 | 二阶 | 三阶 | 三阶次全改善 / 全退化 |
|---|---|---|---|---|
| 口颌 | 11 / 9 / 0 | 10 / 10 / 0 | 10 / 10 / 0 | 9 / 8 |
| 全部表情 | 10 / 10 / 0 | 11 / 9 / 0 | 11 / 9 / 0 | 9 / 7 |
| 其余表情 | 10 / 10 / 0 | 11 / 9 / 0 | 11 / 9 / 0 | 9 / 8 |

固定风险作用于干净表情预测的 51 通道及原训练差分支撑。自由生成口颌误差在输出轨迹上与真值比较，按另一评价支撑和通道子集归约。表中方向差异限定了用固定风险筛选生成效果的范围。它无法识别训练中介、抖动根因、真实自然度或语音协调。全部原始收益和退化、v5 三条 REGRESSION_STOP、历史 producer 认证及原 neural 最终 RNG/flags 边界保留。本轮读取的都是公开标量及来源校验，研究主机、生成、评分、模型、训练和研究数据传输均为零。

唯一下一步为 C010_IAT_FACE_DERIVATIVE_SUBGROUP_CANCELLATION。核验其余表情通道的改善是否抵消同一时段的口颌退化，使全表情导数误差下降。

[540 项自由生成方向](../../logs/c010_IAT_expression_derivative_fixed_risk_transfer_screen_JSON_20261112_v1/expression_derivative_fixed_risk_transfer_coordinates.csv) · [66 项固定风险和逐阶计数](../../logs/c010_IAT_expression_derivative_fixed_risk_transfer_screen_JSON_20261112_v1/iat_expression_derivative_fixed_risk_transfer_screen.json) · [唯一下一步](../../logs/c010_IAT_expression_derivative_fixed_risk_transfer_screen_JSON_20261112_v1/next_single_unit.json)
