# C-010 v535 · 整窗腕部幅度与跨块原生旋转幅度代价

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。对齐五段录制、两个固定种子、双侧共 20 个键。E9、I、AT 三臂的整窗与六个块共 420 项原生手臂幅度绝对误差逐项匹配原表，每个支持内三臂共享同一参考。输入为已发布的预测和参考原始幅度标量。

原生 SO(3) 幅度采用有序且含自身帧对。整窗 3,600 对中，600 对在同一 10 帧块内，3,000 对跨块。设整窗幅度平方为 F，六块幅度平方的均值为 W，跨块平均平方距离 X＝(6F−W)/5。逐臂用精确有理数重建预测和参考的 W、X，比较原单位 rad² 下各自的绝对误差。跨块包含相邻块边界两侧的近邻帧。

**AT 相对 I 有 11/20 个整窗腕部幅度退化键，其中 8/11 个同侧跨块原生旋转幅度误差也增大，达到预设半数门槛。**

| 纳入键的代价 | AT 对 I 改善 / 退化 / 持平 | AT 对 E9 改善 / 退化 / 持平 |
|---|---:|---:|
| 整窗腕部幅度，cm | 0 / 11 / 0 | 7 / 4 / 0 |
| 整窗原生手臂 RMS 幅度，rad | 4 / 7 / 0 | 5 / 6 / 0 |
| 整窗原生手臂平方幅度，rad² | 4 / 7 / 0 | 5 / 6 / 0 |
| 块内原生平均平方距离，rad² | 8 / 3 / 0 | 4 / 7 / 0 |
| 跨块原生平均平方距离，rad² | 3 / 8 / 0 | 5 / 6 / 0 |

| 种子或侧别 | 纳入键 | 其中跨块原生误差退化 |
|---|---:|---:|
| 1234 | 3/10 | 3 |
| 4321 | 8/10 | 5 |
| LeftHand | 7/10 | 6 |
| RightHand | 4/10 | 2 |

纳入键涉及 8 个录制与种子组合。完整 289 项成本中 AT 相对 I、E9 出现退化的组合分别为 8、8 个。表情命名成本出现退化的组合分别为 8、8 个。逐例保留原始收益、退化、原生有符号误差及三个 REGRESSION_STOP。

本轮量化了整窗腕部退化与两种原生帧对支持的同例关系。结论限于既有固定配对端点。该分解无法识别频带、腕部幅度的欠过方向、具体关节作用或 FM 的因果来源。自然度、语音协调和原 neural 最终 RNG/flags 保持未知。模型调用、训练、远程计算和传输均为零。

唯一下一步为 C010_PRIMARY_CARTESIAN_KINEMATIC_SUPERVISION_EVIDENCE。核验 DiffSHEG 和 MDM 原始论文的几何监督及消融，检查它们能否为当前 FM 的位置、幅度、表情与时间协调联合纠错提供可转用证据。

[逐腕跨块代价](../../logs/c010_IAT_world_wrist_native_cross_block_amplitude_tradeoff_JSON_20261111_v1/world_wrist_native_cross_block_amplitude_tradeoff.csv) · [精确分解与完整成本](../../logs/c010_IAT_world_wrist_native_cross_block_amplitude_tradeoff_JSON_20261111_v1/iat_world_wrist_native_cross_block_amplitude_tradeoff.json) · [唯一下一步与原始论文](../../logs/c010_IAT_world_wrist_native_cross_block_amplitude_tradeoff_JSON_20261111_v1/next_single_unit.json)
