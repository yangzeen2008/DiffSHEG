# C-010 v569 · 固定首段时接缝与段内 jerk 的改动下界

更新于 2026-11-12。**AT 相对 I 的 20 个腕部键中，14 个仍被固定首 30 帧直接排除幅度恢复。其余键中，5 个若能恢复幅度，接缝和段内的三阶差分向量至少有一类必须改变。另一个键下界为零。** 对这 5 个键，若固定段内三阶向量，接缝改动 RMS 下界最大为 0.110847 m/s³。若固定接缝向量，段内改动 RMS 下界最大为 0.0937286 m/s³。

位置改动可由 9 个接缝和 21 个可改段内三阶差分终点的反演列线性表示。逐列检查了首 30 帧和全部 57 个差分模板。将两组反演列分别在对应位置支持去均值，用整数 Gram 矩阵、正权绝对行和及 Rayleigh 核验给出谱范数界。对整窗和每个短块，必要式为 E ≤ aₛJₛ+aᵢJᵢ。E 取 v567 的腕点改动下界，Jₛ、Jᵢ 分别是 9 和 48 个模板上相对原 AT 的物理 jerk 向量改动 RMS。整窗系数 aₛ≈19.9584、aᵢ≈45.9096，单位为 cm/(m/s³)。逐例证据保留系数向上、E 向下的有理包络以及各支持轴截距的精确平方。

每个轴下界取整窗及短块必要界的最大值。首个正的续段块给出在段内差分固定时，最晚须在该块末帧前或当帧改变某个接缝模板的条件。它无法指定实际修改哪一个模板。精确接缝单位脉冲证实段内差分可全部固定而位置改变。两组差分都固定时，递推给出零位置改动。

| 录制 | 种子 | 腕 | 固定首段的阻断短块 | 段内固定时接缝 RMS 下界（m/s³） | 接缝固定时段内 RMS 下界（m/s³） | 首个正的续段短块 |
|---|---:|---|---|---:|---:|---|
| val_chain_00000 | 1234 | LeftHand | 0:10/10:20/20:30 | — | — | — |
| val_chain_00000 | 1234 | RightHand | 0:10/10:20/20:30 | — | — | — |
| val_chain_00000 | 4321 | LeftHand | 20:30 | — | — | — |
| val_chain_00000 | 4321 | RightHand | — | 0.012326 | 0.0104225 | 30:40 |
| val_chain_01000 | 1234 | LeftHand | 0:10/20:30 | — | — | — |
| val_chain_01000 | 1234 | RightHand | 10:20 | — | — | — |
| val_chain_01000 | 4321 | LeftHand | 0:10/10:20 | — | — | — |
| val_chain_01000 | 4321 | RightHand | — | 0.0159154 | 0.00590844 | 50:60 |
| val_chain_02000 | 1234 | LeftHand | 20:30 | — | — | — |
| val_chain_02000 | 1234 | RightHand | 20:30 | — | — | — |
| val_chain_02000 | 4321 | LeftHand | 10:20 | — | — | — |
| val_chain_02000 | 4321 | RightHand | 0:10/10:20/20:30 | — | — | — |
| val_chain_03000 | 1234 | LeftHand | — | 0.110847 | 0.0937286 | 30:40 |
| val_chain_03000 | 1234 | RightHand | — | 0 | 0 | — |
| val_chain_03000 | 4321 | LeftHand | 0:10/10:20/20:30 | — | — | — |
| val_chain_03000 | 4321 | RightHand | — | 0.0855213 | 0.0461563 | 30:40 |
| val_chain_04000 | 1234 | LeftHand | 0:10/10:20/20:30 | — | — | — |
| val_chain_04000 | 1234 | RightHand | 0:10/10:20 | — | — | — |
| val_chain_04000 | 4321 | LeftHand | 10:20/20:30 | — | — | — |
| val_chain_04000 | 4321 | RightHand | — | 0.0194022 | 0.00720288 | 50:60 |

这些是必要界，落在允许一侧仍无法确认真实修复可行。它们也不决定原 jerk 模长或对真值误差的增减。讨论 v5 全部成本、三条 REGRESSION_STOP、历史 producer 认证、自然度、双腕及语音协调和原 neural 最终 RNG/flags 的边界保留。研究主机、模型、训练、原评分和数据传输均为零。

唯一下一步为 C010_IAT_FIXED_PREFIX_SPLICE_NECESSARY_GATE。用已发布值核验两个固定首续段拼接方向可直接继承的短块幅度和零阶姿态、口颌重建代价。接缝、整窗及其它代价仍需单独证据。

[20 个配对的轴下界](../../logs/c010_IAT_wrist_seam_interior_edit_budget_tradeoff_JSON_20261112_v1/wrist_seam_interior_edit_budget_tradeoff.csv) · [反演和逐支持必要界](../../logs/c010_IAT_wrist_seam_interior_edit_budget_tradeoff_JSON_20261112_v1/iat_wrist_seam_interior_edit_budget_tradeoff.json) · [唯一下一步](../../logs/c010_IAT_wrist_seam_interior_edit_budget_tradeoff_JSON_20261112_v1/next_single_unit.json)
