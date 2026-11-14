# C-010 结果与讨论 v405 · 第 24 帧最小平方速度转移

2026-11-11，触发 UTC 2026-11-11T14:33:03.575Z。沿用 [v404 的固定范数排除](2026-11-11-c010-results-discussion-draft-v404.md)。固定 GT20_std002 暖右 v392 第 20–21 帧和 50 nm 总弧长，允许从第 22–23 帧向第 24 帧转移平方速度。第 24 帧的 D3 起点 22 点积收益至少为 1.87690887e-05，D2 起点 24 点积变化须非负。 [最小范数证书、有限方向与完整代价](../../logs/c010_v329_saved_warm_right_frame24_minimum_speed_transfer_JSON_20261111_v1/warm_right_frame24_minimum_speed_transfer.json)

**第 24 帧所需最小平方速度落在 [0.0051419838, 0.0051419938]。** 相对 v392 的 0.00394819695，至少需转入约 0.00119378692 的平方速度，增幅约 30.2362556%。该值约为后段可用平方速度的 7.59413348%。

下界用整个后段平方速度预算界定两个球面有限余项，把有限门转成两个必要的线性半空间。两个正对偶权重给出最小范数。上界取满足充分斜率的第 24 帧分量，统一缩放第 22–23 帧以保持总弧长。该方向的第 24 帧 D3 点积收益为 [1.87691088e-05, 1.87691435e-05]，D2 点积变化为 [2.41229179e-14, 6.5583451e-14]。两项局部门均通过，D2 余弦门仍退化。

完整 49 项比较中 40 项通过、9 项失败。D2 相对能量门和两个绝对 1% RMS 门通过，D2、D3 分别回收原 RMS 增量的 [1.18184038, 1.18184803]% 和 [1.12549895, 1.12551104]%。第 20 帧份额约 79.999999%。 [109 项区间](../../logs/c010_v329_saved_warm_right_frame24_minimum_speed_transfer_JSON_20261111_v1/warm_right_frame24_minimum_speed_transfer.json)

| 失败的比较 | 有限余量 |
|---|---:|
| D3_free_start21_cosine_gain | [-4.47373928e-08, -4.4367876e-08] |
| D3_free_start22_cosine_gain | [-1.321613e-08, -1.31225964e-08] |
| frame22_forearm_orientation_Frobenius_sq_gain | [-7.01372993e-12, -5.45203718e-12] |
| D1_start23_cosine_gain | [-4.83955148e-10, -4.75474567e-10] |
| frame24_wrist_position_sq_gain | [-2.83080908e-12, -2.82038158e-12] |
| frame24_forearm_orientation_Frobenius_sq_gain | [-3.26307269e-10, -3.24757847e-10] |
| D2_free_start24_cosine_gain | [-6.89764475e-09, -6.88585275e-09] |
| D3_free_start24_cosine_gain | [-1.49108153e-09, -1.48857752e-09] |
| D1_start23_MSE_gain | [-3.70981679e-10, -3.66429396e-10] |

v399 的最小 D2 起点 24 余弦让步界、其余 45 项通过、两项释放 D3 成本及 v398 原阈值排除保留。v399 的全部 109 项及既有 94/306/30、v329/v303/v322 比较继续作为基线。 [原质量与代价账本](../../logs/c010_v329_saved_warm_right_at_50nm_minimum_D2_start24_concession_JSON_20261111_v1/warm_right_at_50nm_minimum_D2_start24_concession.json)

结论限于该输入、冻结窗口和两项目标点积约束。保持两项目标点积时能否同时保住第 24 帧姿态仍未知。表情张量按定义相同。实际 FM 推理、完整姿态与表情质量、自然度、语音协调、跨输入、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。v353 原生 STOP、v359 退出及恢复记录保留。

已存来源核对 0.219s，最小范数和区间分析 4.156s。脚本编写和预检查未单独计时。远端、传输、模型调用、训练和新增有限模型端点均为零。 [调用与时间](../../logs/c010_v329_saved_warm_right_frame24_minimum_speed_transfer_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步在同一预算内检验两项目标点积要求能否与第 24 帧原腕位及前臂朝向两项保护同时成立。 [冻结单元](../../logs/c010_v329_saved_warm_right_frame24_minimum_speed_transfer_JSON_20261111_v1/next_single_unit.json)
