# C-010 结果与讨论 v353 · 第 23 帧保骨长切向释放

2026-11-11，触发 UTC 2026-11-11T09:57:58.999Z。接续 [v352 的有限位移限制](2026-11-11-c010-results-discussion-draft-v352.md)。在同一 GT20_std002 暖段和既有 v322/v329 端点中，仅新增第 23 帧腕部的两个球面自由度。前臂中心固定，用最小前臂旋转和腕部反旋转定义该几何干预，前缀及第 24 帧以后固定。原 16 项严格约束定义保持，新增 D1 晚段 23–32 与 D2/D3 起点 23 的残差和余弦非退化约束。 [冻结对照](../../logs/c010_v329_right_sphere_release23_CPU_20261111_v1/plan.json)

v349 的 26×26 Gram 在冻结第 23 帧后逐项精确复现。两个 v351 正系数零和在新增切平面上的残差范数平方分别为 2.0162783 和 1.9738211。 精确有理见证同时满足 16 项严格和 6 项非退化约束，最小归一化斜率分别为 0.0048042833、0.0048042833。 报告栏中有利斜率为负的指标为 D1_start19_MSE_gain、D1_start23_cosine_gain、frame20_forearm_orientation_Frobenius_sq_gain、frame20_wrist_position_sq_gain、frame21_forearm_orientation_Frobenius_sq_gain、frame21_wrist_position_sq_gain、frame23_forearm_orientation_Frobenius_sq_gain、frame23_wrist_position_sq_gain。 [独立验算与代价](../../logs/c010_v329_right_sphere_release23_CPU_20261111_v1/frame23_release_result.json)

原生发布保留 STOP。汇总重复嵌入已经单独导出的 Gram 与见证，触发 1 MiB 单文件上限。标量文件为 647,562 字节，已由独立退出 SHA 确认，按其内容独立验算。双原生退出码为 1，原状态恢复通过，本轮没有重试。 [原生终态](../../logs/c010_v329_right_sphere_release23_CPU_20261111_v1/readback/terminal_lifecycle.json)

该结果的范围是单一端点的保骨长切向扰动。原 v352 固定第 23–25 帧的有限限制继续适用。表情张量由干预定义保持相同，模型有限位移、自然度、语音协调、跨样本和完整姿态质量仍未知。原 neural 最终 RNG/flags 与旧 U2 S 点积保持未知。

v329 相对原基点仍有 31 项越门升高和 4 项余弦下降，原联合筛查失败。相对 v303 有 5 项升高、55 项下降、1 项余弦下降。相对 v322 有 6 项升高、24 项下降、14 项余弦下降。保留原 94/306/30 和表情负对照。 [既有完整质量账本](../../logs/c010_v322_late_right_D1_active_residual_compensated_CPU_20261111_v1/readback/v329_original_and_v303_full_quality.json)

源准备 146.944s，固定主机上传与校验 9.218s，研究至独立退出回读 69.594s，其中 worker 65.593s、退出回读 1.532s。无训练、ODE rollout、持久更新或新有限模型端点。 [全部调用与时间](../../logs/c010_v329_right_sphere_release23_CPU_20261111_v1/all_cost_time_and_calls.json)

唯一下一步。仅用已保存的 v353 见证与合法标量，检验该方向能否给出满足 16+6 的正弦长安全域，并量化姿态、幅度代价。先核定第 23 帧半径的合法下界及完整曲率输入，缺项保持未知。 [冻结单元](../../logs/c010_v329_right_sphere_release23_CPU_20261111_v1/next_single_unit.json)
