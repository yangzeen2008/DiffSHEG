# C-010 v531 · 固定肘角下，肩部幅度对两类代价的相反作用

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。本轮冻结一条 3 cm、4 cm 的平面两连杆。六个 10 帧块均为前五帧负肩角、后五帧正肩角，15 fps。参考的肘角为 π/2，肩部半摆幅为 π/6。两条预测均保持肘角 0 和相同相位。干预只将肩部半摆幅从 arcsin(5/14) 提高到 π/6。

两种预测的肩到腕距离均为 7 cm，参考为 5 cm。腕点两姿态的弦长等于肩到腕距离乘 2sin(半摆幅)。基线、干预、参考的弦长分别为 **5、7、5 cm**。各块的唯一无序帧对中 25/45 跨姿态，整窗为 900/1770。腕部 RMS 两两距离幅度误差因此从 0 增加到 2√(5/9) cm（每块）和 2√(30/59) cm（整窗）。对于原生旋转指标的两关节类比，跨姿态的有序帧对占一半，肘角恒定，组 RMS 幅度恰为肩部半摆幅。旋转幅度误差从 π/6−arcsin(5/14) 降为 0。

| 解析代价 | 基线 → 只改肩幅度 |
|---|---:|
| 每块原生旋转 RMS 幅度误差，rad | 0.158392 → 0 |
| 每块腕部 RMS 幅度误差，cm | 0 → 1.49071 |
| 整窗腕部位置 RMS 误差，cm | 5.70313 → 5.65685 |
| 段内腕部 jerk RMS 绝对误差，m/s³ | 0 → 67.5 |
| 接缝腕部 jerk RMS 绝对误差，m/s³ | 0 → 95.4594 |

三条轨迹的差分均由相同二值相位序列乘弦向量得到。基线与参考弦长相等，一至三阶原始差分 RMS 在各范围相同。干预弦长是参考的 7/5，所有这些原始 RMS 随之上升。整窗位置 RMS 略改善，块内与整窗的腕部幅度均退化。逐项记录 26 个腕部和 10 个局部旋转解析代价。原 289 项已发布成本和三个 REGRESSION_STOP 保留。

本轮给出了一种产生两类幅度指标异向变化的充分几何机制，且只改变肩部摆幅。实际 I/AT 用例中的关节姿态、时序、幅度来源、表情联动、自然度、语音协调及原 neural 最终 RNG/flags 仍未知。模型调用、训练、远程计算和传输均为零。

唯一下一步为 C010_IAT_FK_ELBOW_BRANCH_AMPLITUDE_POSE_CONTROL。检查在肩部摆幅固定时，两条都能精确匹配旋转和腕部幅度的肘角分支是否仍有相反的位置代价。

[逐项解析代价](../../logs/c010_IAT_fk_shoulder_excursion_amplitude_counterexample_JSON_20261111_v1/fk_shoulder_excursion_amplitude_counterexample.csv) · [精确几何证据与原成本](../../logs/c010_IAT_fk_shoulder_excursion_amplitude_counterexample_JSON_20261111_v1/iat_fk_shoulder_excursion_amplitude_counterexample.json) · [唯一下一步](../../logs/c010_IAT_fk_shoulder_excursion_amplitude_counterexample_JSON_20261111_v1/next_single_unit.json)
