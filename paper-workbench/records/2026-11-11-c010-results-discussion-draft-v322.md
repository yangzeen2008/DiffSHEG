# C-010 结果与讨论 v322 · 一次残差补偿通过十项投影与有限局部门限，原联合筛查仍失败

2026-11-11，触发 UTC 2026-11-11T06:58:26.142Z。接续 [v321 误差界与冻结补偿](2026-11-11-c010-results-discussion-draft-v321.md)。同一 E9、t = 0.25、噪声及两种原前缀条件，复原精确 v303，按冻结的十维中点构造一次修正。十项实际投影和两个半径全部通过。中点求解使用 v320 已存中心残差，只构造一个新 FP32 候选，原验收目标和容差保持。实际增量 L2 为 1.56483291e-05，相对原基点总 L2 为 0.00119390073。 [投影与半径](../../logs/c010_v303_ten_saved_residual_compensated_finite_CPU_20261111_v1/readback/v322_ten_signed_projection_qualification.json)

**冻结有限局部假说得到支持。** 冷段左手最大跨度误差减少 0.00317189955 cm，唯一帧对 [1, 33] 保持。暖段全段和自由区最大帧对分别保持 [15, 33] 和 [20, 33]。暖段左手跨前缀 D3 对齐余弦增加 0.000133763648，超过冻结门限 6.52222272e-05，向量残差 RMS 下降 0.0387909044 m/s³。自由区 D3 的预测 RMS、余弦和向量残差 RMS 分别变化 -0.00125719102 m/s³、+2.19751111e-05、-0.00159828813 m/s³，均达标。原 v303 局部门限与全量表情负对照通过。 [有限端点](../../logs/c010_v303_ten_saved_residual_compensated_finite_CPU_20261111_v1/readback/v303_ten_saved_residual_compensated_descent.json)

| 暖段左手跨度误差 | 相对 v303 变化 cm | 直接门限 cm |
|---|---:|---:|
| LeftHand/all34/pair_RMS | -0.000504810952 | 3.3115691e-05 |
| LeftHand/all34/pair_max | -4.00893643e-06 | 6.70365821e-05 |
| LeftHand/free_internal/pair_max | +4.07653636e-06 | 1.13852227e-05 |


相对 v303 有 26 项越门下降、0 项越门升高和 4 项原始余弦下降。相对原基点仍有 36 项越门升高和 5 项余弦下降，均为 v303 已有条目，余弦未知 0。5 项原基点余弦退化全属右手 D1，其中冷段全段和自由区共享支撑。原联合筛查失败。结论限于同一输入的一次有限参数干预，两个前缀条件重叠。自然度、语音协调、跨样本转移、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。v320 安装前 STOP 与 claim 保留。 [完整 94/306/30 及代价](../../logs/c010_v303_ten_saved_residual_compensated_finite_CPU_20261111_v1/readback/v322_original_and_v303_full_quality.json)

固定主机一次，6 个原生根、30 个 G-private VJP、8 个 FK、8 个 Torch FK、10 项实际投影，2 次临时安装和 2 次恢复。双原生退出码 0/0，53 项独立 SHA。训练、ODE 与持久更新为 0。worker 51.422s、全程 55.484s、退出回读 1.640s，源准备 75.475s、传输和预检 7.953s 分记。 [资源与恢复](../../logs/c010_v303_ten_saved_residual_compensated_finite_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步仅用已存暖右 D1 向量标量，检验第 19→20 帧跨前缀差分是否解释相对原基点的全段余弦损失过半。 [冻结下一单元](../../logs/c010_v303_ten_saved_residual_compensated_finite_complete_JSON_20261111_v1/next_single_unit.json)
