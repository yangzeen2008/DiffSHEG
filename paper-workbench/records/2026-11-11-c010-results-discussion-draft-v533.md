# C-010 v533 · 整窗腕部幅度和 jerk 收益中的位置代价

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。五段录制、两个固定种子、双腕共 20 个键。按冻结规则选出 AT 相对 I 同时严格降低整窗腕部两两距离 RMS 幅度误差与整窗 jerk RMS 绝对误差的用例，再判断其整窗位置 RMS 是否增大。严格符号依据已发布原二进制浮点成本的精确差值。jerk 成本是两个原始 RMS 标量之差的绝对值。

**6/20 个键符合两项条件，其中 1/6 个整窗位置误差退化，低于预设半数门槛。**

| 纳入键的成本 | AT 对 I 改善 / 退化 / 持平 | AT 对 E9 改善 / 退化 / 持平 |
|---|---:|---:|
| 整窗腕部 RMS 幅度 | 6 / 0 / 0 | 2 / 4 / 0 |
| 整窗腕部 jerk RMS 绝对误差 | 6 / 0 / 0 | 6 / 0 / 0 |
| 整窗腕部位置 RMS | 5 / 1 / 0 | 3 / 3 / 0 |
| 整窗腕部速度 RMS 绝对误差 | 4 / 2 / 0 | 0 / 6 / 0 |
| 整窗腕部加速度 RMS 绝对误差 | 5 / 1 / 0 | 6 / 0 / 0 |
| 同侧原生手臂姿态 MSE | 4 / 2 / 0 | 4 / 2 / 0 |

| 种子或录制 | 纳入键 | 其中位置退化 |
|---|---:|---:|
| 1234 | 5/10 | 1 |
| 4321 | 1/10 | 0 |
| val_chain_00000 | 2/4 | 0 |
| val_chain_01000 | 2/4 | 1 |
| val_chain_02000 | 1/4 | 0 |
| val_chain_03000 | 1/4 | 0 |
| val_chain_04000 | 0/4 | 0 |

纳入键涉及 5 个录制和种子组合。完整 289 项代价中，AT 相对 I 有 5 个组合出现退化，相对 E9 有 5 个。表情命名代价出现退化的组合分别为 5 和 5 个。逐例保留全部原成本及三个 REGRESSION_STOP。

本轮把 v532 的解析动机落到既有端点的条件性频数上。结果适用于固定录制、种子和既有配对比较。实际肘角分支、jerk 向量方向、FM 失配来源、自然度、语音协调及原 neural 最终 RNG/flags 仍未知。模型调用、训练、远程计算和传输均为零。

唯一下一步为 C010_IAT_NATIVE_SIGNED_AMPLITUDE_DISCORDANCE。利用此前已发布的原生有符号幅度读回，判断腕部退化而手臂旋转幅度改善的块是否多数仍在参考幅度同一侧。

[逐腕配对代价](../../logs/c010_IAT_wrist_amplitude_jerk_gains_pose_tradeoff_JSON_20261111_v1/wrist_amplitude_jerk_gains_pose_tradeoff.csv) · [分层结果与完整成本](../../logs/c010_IAT_wrist_amplitude_jerk_gains_pose_tradeoff_JSON_20261111_v1/iat_wrist_amplitude_jerk_gains_pose_tradeoff.json) · [唯一下一步](../../logs/c010_IAT_wrist_amplitude_jerk_gains_pose_tradeoff_JSON_20261111_v1/next_single_unit.json)
