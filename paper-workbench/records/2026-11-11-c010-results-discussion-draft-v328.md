# C-010 结果与讨论 v328 · 一次舍入后仅暖右 D1 对齐投影越门，安装前停止

2026-11-11，触发 UTC 2026-11-11T07:34:56.780Z。接续 [v327 四项一阶证书](2026-11-11-c010-results-discussion-draft-v327.md)。同一 E9、t = 0.25、噪声及两种原前缀条件，复原精确 v322，按冻结四维中点构造一次修正。十项既有 v322 投影与四个 v327 梯度 SHA 匹配。四维 Decimal 中点的精确残差为零。实际增量 L2 为 4.95033906e-06，相对原基点总 L2 为 0.00119389481，两个半径均通过。三项保护投影合格。暖右晚段 D1 余弦投影达到冻结目标的 97.843895% 至 97.843900%，其认证区间距容差带至少 8.51688507e-07。按原门限在修正安装前触发 STOP。 [安装前认证](../../logs/c010_v322_late_right_D1_four_response_finite_CPU_20261111_v1/readback/v328_four_signed_projection_qualification.json)

| 响应 | 一阶目标 | 实际投影认证区间 | 绝对容差 | 判定 |
|---|---:|---:|---:|---|
| GT20_std002/RightHand/later_free_23_32/derivative1/uncentered_alignment_cosine | +7.36690742e-05 | [+7.20806913e-05, +7.2080695e-05] | +7.36690742e-07 | 越门 |
| GT20_std002/RightHand/later_free_23_32/derivative1/prediction_RMS | +0 | [-2.22344222e-07, -2.2234183e-07] | +1.60268308e-05 | 通过 |
| LeftHand/all34/pair_max | +0 | [-2.19218585e-08, -2.18909517e-08] | +1.67590453e-05 | 通过 |
| GT20_std002/LeftHand/prefix_crossing/derivative3/uncentered_alignment_cosine | +0 | [+1.61398562e-07, +1.61407128e-07] | +8.45563555e-06 | 通过 |

终态恢复通过，整模型哈希与原值一致。v328 本轮没有新有限质量证据。v322 的原基点 36 项越门升高、5 项余弦下降和原联合筛查失败均保留。相对 v303 的 26 项越门下降、零项越门升高和 4 项余弦下降保留。自然度、语音协调、跨样本转移、原 neural 最终 RNG/flags 与旧 U2 S 点积保持未知。 [原生 STOP](../../logs/c010_v322_late_right_D1_four_response_finite_CPU_20261111_v1/readback/terminal_lifecycle.json)

固定主机一次，5 个原生根、34 个 G-private VJP、7 个 FK、7 个 Torch FK、14 项实际投影，2 次临时安装和 2 次恢复。双原生退出码 1/1，43 项独立 SHA。训练、ODE 与持久更新为 0。worker 60.750s、全程 64.422s、退出回读 1.312s，源准备 205.895s、传输和预检 8.282s 分记。 [资源与恢复](../../logs/c010_v322_late_right_D1_four_response_finite_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步只对暖右晚段 D1 余弦加入一次已存有符号残差补偿 1.58838108e-06。三项保护目标和四项实际投影验收保持，两个半径合格后才测一次有限端点。 [冻结下一单元](../../logs/c010_v322_late_right_D1_four_response_finite_STOP_complete_JSON_20261111_v1/next_single_unit.json)
