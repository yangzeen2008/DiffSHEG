# C-010 v553 · 同时段联合保护阻断项的幅度

更新于 2026-11-12。**AT 相对 I 的 20 个时段中，9 个至少有一项对称相对退化超过 0.10，未达到预设的 15/20 门槛。** 排除单侧为零和本轮标记的小分母项后，仍有 9/20 个时段超过阈值。

沿用 v552 的 60 个配对时段和 720 项原坐标。对每项候选代价 a、对照代价 b，以精确分数计算 2(a−b)/(a+b)，两者都为零时记 0。原单位差值始终保留。小分母标签用于敏感性检查，定义为同一精确字段和比较内，正分母不超过正分母中位数的 1/100。这个定义不涉及其它量纲。0.10 只是描述性阈值，b>0 时相当于 a/b 大于 21/19，原质量门仍按 v5 判定。

| 比较 | 有退化时段 / 20 | 超阈时段 / 20 | 排除小分母及单侧零后 / 20 | 超阈坐标 / 240 |
|---|---:|---:|---:|---:|
| I / E9 | 20 | 20 | 20 | 88 |
| AT / E9 | 20 | 20 | 20 | 75 |
| AT / I | 20 | 9 | 9 | 14 |

下表是 AT / I 各组最大的相对退化，同时列出各自原单位变化。AT / I 的单侧为零项为 0，两侧为零为 0，小分母标签为 0。

| 代价组 | 录制 / 种子 | 原字段 | 对称相对变化 | 原单位差 | 零值状态 / 小分母 |
|---|---|---|---:|---|---|
| 双腕短块幅度 | val_chain_00000 / 1234 | world_hand_errors/pairwise_RMS_absolute_GT_error_cm/20:30/RightHand | 1.597079 | +0.5076714 cm | neither_zero / False |
| 双臂姿态 | val_chain_00000 / 1234 | segment_errors/gesture_pose/first_0:30/left_arm | 0.108394 | +0.001664382 rad^2 | neither_zero / False |
| 口颌 | val_chain_01000 / 1234 | segment_errors/face_reconstruction/later_30:60/mouth_jaw | 0.287403 | +0.00139767 coefficient^2 | neither_zero / False |

这把逐项退化的存在与其相对幅度分开。相对增幅大不能给出知觉重要性，也不能跨单位合成严重度。全部正负差值与 v5 三条 REGRESSION_STOP 保留。实际动作自然度、语音协调、历史 producer 认证和原 neural 最终 RNG/flags 边界保持。未读取封存材料、波形或动作，研究主机、指标重算、模型、训练和研究数据传输均为零。

唯一下一步为 C010_IAT_EXPRESSION_DERIVATIVE_FIXED_RISK_TRANSFER_SCREEN。对照已发布的三个表情导数固定风险分量和自由生成口颌导数代价，核验低风险是否能同时保护同一生成时段的三个导数误差。

[720 项相对与原单位变化](../../logs/c010_IAT_period_regression_magnitude_screen_JSON_20261112_v1/period_regression_magnitude_coordinates.csv) · [逐时段与小分母检查](../../logs/c010_IAT_period_regression_magnitude_screen_JSON_20261112_v1/iat_period_regression_magnitude_screen.json) · [唯一下一步](../../logs/c010_IAT_period_regression_magnitude_screen_JSON_20261112_v1/next_single_unit.json)
