# C-010 v518 · 腕部幅度块的收益能否跨固定种子保持

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。5 段录制、双手、6 个不重叠的 10 帧块，共 60 个坐标。使用已发布的世界腕部两两距离 RMS 幅度误差，逐坐标核对两个固定种子下的 AT−I。交互定义为种子 1234 的 AT−I 减种子 4321 的 AT−I。精确比较原成本的二进制浮点表示，所有块值和符号经 v503 同例记录核对。

| 种子 | AT 相对 I 改善 | 退化 | 持平 |
|---|---:|---:|---:|
| 1234 | 37 | 23 | 0 |
| 4321 | 35 | 25 | 0 |

**双种子均改善 23/60，双种子均退化 11/60，方向翻转 26/60，至少一个种子持平 0/60。** 冻结的 30/60 门槛未达到。交互绝对值范围 0.0290–1.7660 cm。

在 23 个双种子 AT−I 均改善的块中，2 个在两个种子下也优于 E9。23 个所在的录制在两个种子下均同时出现 AT 相对 I 的其他已发布成本退化，23 个在两个种子下均有 AT 相对 E9 的成本退化。逐例保留 I、AT 相对 E9 的方向，并给出每段录制与种子对应的完整 native173、段内与世界腕部成本。

本轮量化了 AT 的局部幅度收益对固定种子的依赖。方向翻转表明同一配对差值会随种子改变。结论限于这 5 段录制和两个固定种子，手别和块共享录制。噪声作用位置、模型原因、跨样本可迁移性、自然度、语音协调和原 neural 最终 RNG/flags 仍未知。三个 REGRESSION_STOP 保留。模型调用、训练、远程计算和传输均为零。

唯一下一步为 C010_IAT_AMPLITUDE_POSITION_ERROR_LOWER_BOUND。利用六个幅度块的已发布误差，推导同腕整窗位置 RMS 的下界，并与 v517 的段内加速度下界比较。

[逐块双种子结果](../../logs/c010_IAT_amplitude_block_seed_pairing_interaction_JSON_20261111_v1/amplitude_block_seed_pairing_interaction.csv) · [证据与完整成本](../../logs/c010_IAT_amplitude_block_seed_pairing_interaction_JSON_20261111_v1/iat_amplitude_block_seed_pairing_interaction.json) · [唯一下一步](../../logs/c010_IAT_amplitude_block_seed_pairing_interaction_JSON_20261111_v1/next_single_unit.json)
