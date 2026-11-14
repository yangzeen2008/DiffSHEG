# C-010 v532 · 幅度相同的两条肘角分支及其腕部位置代价

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。复用 v531 的平面两连杆、60 帧相位、15 fps 和参考。固定肩部半摆幅 π/6。若常量肘角为 θ，腕点两姿态的弦长平方为 25＋24cosθ cm²。精确匹配参考的 25 cm² 要求 cosθ＝0，所以模 2π 恰有 +π/2、−π/2 两条分支。两者都精确匹配手臂旋转与腕部位移幅度，且在整窗、段内和接缝的一至三阶原始差分 RMS 全部等于参考。

参考肘角为 +π/2。正分支逐帧等于参考。反射分支的腕点减参考等于由肩角旋转后的 (0,−8) cm，位置误差每帧都是 8 cm，**超过 v531 基线的 5.70313 cm**。反射分支与参考的有符号横向腕点均值分别为 −2√3 和 +2√3 cm。这个有符号量在该冻结构型中区分两条分支。

| 解析代价 | v531 基线 | +π/2 | −π/2 |
|---|---:|---:|---:|
| 每块手臂旋转 RMS 幅度误差，rad | 0.158392 | 0 | 0 |
| 每块腕部 RMS 幅度误差，cm | 0 | 0 | 0 |
| 整窗腕部位置 RMS 误差，cm | 5.70313 | 0 | 8 |
| 整窗局部旋转姿态 RMS 误差，rad | 1.11635 | 0 | 2.22144 |
| 段内腕部 jerk RMS 绝对误差，m/s³ | 0 | 0 | 0 |
| 段内腕部 jerk 向量 RMS 误差，m/s³ | 150.935 | 0 | 270 |

反射分支的半弦向量为 (2,3/2)，参考为 (−2,3/2)。非零差分的方向余弦为 −7/25，所以即使原始 jerk RMS 一致，逐向量误差仍可变大。保留 36 项原解析口径及九项补充的向量残差，原发布的 289 项完整成本和三个 REGRESSION_STOP 保留。

本轮验证了该几何构型中，匹配无方向的幅度和差分 RMS 仍不足以选择位置正确的肘角。真实 I/AT 的关节分支、差分方向、FM 失配来源、表情联动、自然度、语音协调及原 neural 最终 RNG/flags 仍未知。模型调用、训练、远程计算和传输均为零。

唯一下一步为 C010_IAT_WRIST_AMPLITUDE_JERK_GAINS_POSE_TRADEOFF。在既有腕部成本中检验，整窗幅度和 jerk RMS 误差均下降时，整窗腕部位置误差是否仍会退化。

[逐项两分支代价](../../logs/c010_IAT_fk_elbow_branch_amplitude_pose_control_JSON_20261111_v1/fk_elbow_branch_amplitude_pose_control.csv) · [精确证据与原成本](../../logs/c010_IAT_fk_elbow_branch_amplitude_pose_control_JSON_20261111_v1/iat_fk_elbow_branch_amplitude_pose_control.json) · [唯一下一步](../../logs/c010_IAT_fk_elbow_branch_amplitude_pose_control_JSON_20261111_v1/next_single_unit.json)
