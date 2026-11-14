# C-010 v524 · 腕部摘要相同，保留加速度与 jerk 的幅度校正可行性相反

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。依照冻结的解析对照，在 60 帧、15 fps 的一个腕点坐标上，令 h 在第 15、44 帧各有一个单位脉冲，k 在第 17、46 帧各有一个。帧号从 0 开始，脉冲高 1 cm。令 t 为去均值的帧号，从 h 和 k 都减去 b·t，b＝4/17995 cm/帧，得到 p 和 g。比较 p→g 与 g→p 两种预测、参考指定。

两种指定的 **26 项单腕世界坐标摘要完全相同**，包括三种帧范围上的位置误差、速度与加速度和 jerk 的绝对 RMS 差，以及七个范围的 RMS 与最大两两距离误差。还用精确有理数确认，两条轨迹在整窗、段内、接缝上的原始一、二、三阶差分 RMS 均相同。绝对误差的根式表示和原始 RMS 平方见证据表。

保留每个二阶差分向量要求位置校正为全窗仿射函数。去掉位置均值后，可达到的最小幅度由去除时间线性投影后的能量决定。正向 p→g 的最小中心化 RMS 平方比目标大 0.00001482 cm²，所以任何三维仿射校正均无法精确匹配。反向 g→p 的目标比最小值高 0.00002964 cm²，沿该坐标增加 ±√2·b 的时间斜率均可精确匹配。两种校正都保持每个加速度和 jerk 向量，包括接缝。

| 反向校正 | 整窗位置 RMS，cm | 整窗速度 RMS 绝对误差，m/s |
|---|---:|---:|
| 校正前 | 0.25819889 | 0 |
| 斜率改变量 −√2·b | 0.25817512 | 0.00000007 |
| 斜率改变量 +√2·b | 0.25833741 | 0.00000001 |

负斜率根在精确校正幅度时改善位置，两个根都使三种帧范围的速度 RMS 误差增大。该结果证明这些单腕摘要无法普遍判定校正是否可行。真实 I/AT 用例的可行性、能否通过原关节实现，以及姿态、表情、自然度和语音协调仍待定。保留原 289 项完整成本、三个 REGRESSION_STOP 和原 neural 最终 RNG/flags 的未知。本轮为解析几何证据，模型调用、训练、远程计算和传输均为零。

唯一下一步为 C010_IAT_AFFINE_AMPLITUDE_POSITION_SPEED_FEASIBILITY。推导同时约束整窗位置和速度误差的三维仿射校正判据，并用冻结对照核验。

[单腕摘要逐项核对](../../logs/c010_IAT_affine_amplitude_correction_identifiability_JSON_20261111_v1/affine_amplitude_scalar_equivalence.csv) · [精确几何证据与原成本](../../logs/c010_IAT_affine_amplitude_correction_identifiability_JSON_20261111_v1/iat_affine_amplitude_correction_identifiability.json) · [唯一下一步](../../logs/c010_IAT_affine_amplitude_correction_identifiability_JSON_20261111_v1/next_single_unit.json)
