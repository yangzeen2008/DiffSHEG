# C-010 结果与讨论 v320 · 十项修正的四项实际投影越门，安装前停止

2026-11-11，触发 UTC 2026-11-11T06:46:55.941Z。接续 [v319 十项一阶证书](2026-11-11-c010-results-discussion-draft-v319.md)。同一 E9、t = 0.25、噪声及两种原前缀条件，复原精确 v303，按冻结的十维中点构造一次修正。实际增量和总 L2 分别为 1.55796646e-05 与 0.00119389384，两个半径均合格。十项理想投影可由原 Decimal 中点矩阵和冻结系数精确重算。一次 FP32 舍入后六项实际投影合格，四项完全落在各自容差带外，停止发生于修正安装前。 [安装前认证](../../logs/c010_v303_warm_full_max_cross_D3_ten_finite_CPU_20261111_v1/readback/v320_ten_signed_projection_qualification.json)

| 失败读数 | 一阶目标 | 实际投影认证区间 | 绝对容差 | 区间距容差带 |
|---|---:|---:|---:|---:|
| LeftHand/free_internal/pair_max | 0 | [-3.07071634e-06, -3.07057357e-06] | 2.84630568e-06 | 2.24267889e-07 |
| LeftHand/free_internal/derivative3/prediction_RMS | -0.0014048618 | [-0.00138027741, -0.00138027041] | 1.4048618e-05 | 1.05357785e-05 |
| LeftHand/free_internal/derivative3/uncentered_alignment_cosine | 2.04479783e-05 | [2.02162305e-05, 2.02162903e-05] | 2.04479783e-07 | 2.72081916e-08 |
| LeftHand/prefix_crossing/derivative3/uncentered_alignment_cosine | 0.000130444454 | [0.000128737605, 0.000128737639] | 1.30444454e-06 | 4.02371264e-07 |

四项最小越门距离均大于各自 binary64 点积认证宽度的 450 倍。非零目标保持预定符号，暖段全段最大跨度零响应通过。越门因此能在已表示投影上确定，FP64 组装与最终 FP32 投影误差的各自份额仍待约束。 [原生 STOP](../../logs/c010_v303_warm_full_max_cross_D3_ten_finite_CPU_20261111_v1/readback/terminal_lifecycle.json)

本轮未测新增有限端点。上一有限端点 v317 的暖段全段最大跨度失败保留，直接对 v303 有 8 项越门升高、4 项越门下降、17 项余弦下降。原基点 36 项越门升高、5 项余弦下降，原联合筛查失败。自然度、语音协调、跨样本转移、原 neural 最终 RNG/flags 与旧 U2 S 点积保持未知。

固定主机一次，4 个原生根、30 个 G-private VJP、6 个 FK、6 个 Torch FK、10 项实际投影，1 次临时安装和 1 次恢复。双原生退出码 1/1，40 项独立 SHA。训练、ODE 与持久更新为 0。worker 48.844s、全程 52.688s、退出回读 1.360s，源准备 123.367s、传输和预检 8.031s 分记。 [资源与恢复](../../logs/c010_v303_warm_full_max_cross_D3_ten_finite_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步仅用已存系数、梯度范数、原状态范数界与构造源码，给出 FP64 组装误差的保守上界，检验能否解释四项已认证投影越门。 [冻结下一单元](../../logs/c010_v303_warm_full_max_cross_D3_ten_finite_STOP_complete_JSON_20261111_v1/next_single_unit.json)
