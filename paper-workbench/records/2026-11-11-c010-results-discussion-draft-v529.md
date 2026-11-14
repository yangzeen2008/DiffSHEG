# C-010 v529 · 同侧幅度共同退化的左右交换对照

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。使用 v528 的 60 个录制、种子、10 帧块，每块左右各有腕部与原生手臂旋转幅度误差。保持同一块的全部原数值和退化边际，只交换左右臂的配对标签。以 w、a 表示腕部和手臂退化指示变量，同侧减对侧的共同退化数为 (w左−w右)(a左−a右)。只有两个指标都呈现左右差异的块才会给出非零结果。

| 比较 | 同侧共同退化 | 对侧共同退化 | 同侧减对侧 | 正差 / 负差 / 零差块 |
|---|---:|---:|---:|---:|
| AT / I | 25 | 24 | +1 | 5 / 4 / 51 |
| AT / E9 | 45 | 34 | +11 | 12 / 1 / 47 |

| 固定种子或录制 | AT 对 I 净差 | AT 对 E9 净差 |
|---|---:|---:|
| 1234 | +3 | +4 |
| 4321 | -2 | +7 |
| val_chain_00000 | +1 | +4 |
| val_chain_01000 | +0 | +0 |
| val_chain_02000 | -1 | +1 |
| val_chain_03000 | +1 | +4 |
| val_chain_04000 | +0 | +2 |

**AT 相对 I 的同侧净差在 2/5 段录制为正**，未达到预设的至少三段门槛。另有 1 段为负、2 段为零。作为收益对照，AT 相对 I 的共同改善在同侧与对侧分别为 49 与 48，相对 E9 分别为 35 与 24。全部 289 项配对成本与三个 REGRESSION_STOP 保留。

本轮把 v528 的同侧重合数放到同录制、同种子、同块的边际对照中。零差块无法区分侧别。结果限于这批端点和五段录制，控制为确定性标签交换。实际关节因果贡献、跨样本可迁移性、自然度、语音协调及原 neural 最终 RNG/flags 仍未知。模型调用、训练、远程计算和传输均为零。

唯一下一步为 C010_IAT_TEMPORAL_AMPLITUDE_CONCORDANCE_CONTROL。固定录制、种子和侧别，循环错开六个帧块的臂部标签，检验共同退化是否集中在同一时间块。

[逐块左右交换](../../logs/c010_IAT_lateral_amplitude_concordance_control_JSON_20261111_v1/lateral_amplitude_concordance_control.csv) · [完整证据与原成本](../../logs/c010_IAT_lateral_amplitude_concordance_control_JSON_20261111_v1/iat_lateral_amplitude_concordance_control.json) · [唯一下一步](../../logs/c010_IAT_lateral_amplitude_concordance_control_JSON_20261111_v1/next_single_unit.json)
