# C-010 v528 · 同侧同块腕部与手臂旋转幅度误差

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。对齐五段录制、两个固定种子、双侧与六个 10 帧块，共 120 个坐标。世界腕部指标是唯一无序帧对的位移距离 RMS 绝对误差，单位 cm。原生手臂指标是同侧关节组旋转距离的 RMS 幅度绝对误差，单位 rad，沿用有序含自身帧对的定义。用原二进制浮点成本的精确差值判定方向。

**AT 相对 I 有 48/120 个腕部块退化，其中 25/48 个同侧手臂旋转幅度也退化，达到预设半数门槛。**

| AT 相对 I 腕部方向 | 手臂改善 | 手臂退化 | 手臂持平 |
|---|---:|---:|---:|
| improved | 49 | 23 | 0 |
| regressed | 23 | 25 | 0 |
| tie | 0 | 0 | 0 |

| AT 相对 E9 腕部方向 | 手臂改善 | 手臂退化 | 手臂持平 |
|---|---:|---:|---:|
| improved | 35 | 18 | 0 |
| regressed | 22 | 45 | 0 |
| tie | 0 | 0 | 0 |

| 种子或录制 | AT 相对 I 腕部退化 | 同侧共同退化 |
|---|---:|---:|
| 1234 | 23 | 12 |
| 4321 | 25 | 13 |
| val_chain_00000 | 9 | 8 |
| val_chain_01000 | 10 | 5 |
| val_chain_02000 | 9 | 5 |
| val_chain_03000 | 6 | 1 |
| val_chain_04000 | 14 | 6 |

AT−I 的严格变化范围分开保留。腕部 cm 为 72 项，-1.7112 至 -0.0034639，48 项，0.00076477 至 0.71331。手臂 rad 为 72 项，-0.048029 至 -8.6504e-05，48 项，9.3488e-06 至 0.015193。共同退化涉及 21 个不同录制、种子、块组合，其中 10 个的 mouth_jaw 幅度也退化。表情指标在左右共用，按块去重。腕部退化涉及 10 个录制与种子组合，其 289 项完整成本中，AT 相对 I 有 10 个组合出现退化，相对 E9 有 10 个。保留全部成本、三个 REGRESSION_STOP 和原未知量。

本轮确定了两种幅度测量在同侧同块的方向重合程度。结果限于既有配对端点，块和手别共享录制。旋转组、运动链和时序对腕部误差的因果贡献仍未知，表情幅度方向也无法建立语音协调或自然度。原 neural 最终 RNG/flags 仍未知。模型调用、训练、远程计算和传输均为零。

唯一下一步为 C010_IAT_LATERAL_AMPLITUDE_CONCORDANCE_CONTROL。在同录制、同种子和同块交换左右臂作为配对对照，检验共同退化是否具有侧别特异性。

[逐块配对成本](../../logs/c010_IAT_wrist_and_arm_amplitude_block_concordance_JSON_20261111_v1/wrist_and_arm_amplitude_block_concordance.csv) · [方向矩阵、拆分和完整成本](../../logs/c010_IAT_wrist_and_arm_amplitude_block_concordance_JSON_20261111_v1/iat_wrist_and_arm_amplitude_block_concordance.json) · [唯一下一步](../../logs/c010_IAT_wrist_and_arm_amplitude_block_concordance_JSON_20261111_v1/next_single_unit.json)
