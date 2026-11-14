# C-010 v283 · 双手跨前缀 D3 有限端点的幅度与对齐代价

2026-11-11，本轮触发 UTC 2026-11-11T02:03:21.308Z。接续 [v282 有限步](2026-11-11-c010-results-discussion-draft-v282.md)。原两个基点、十五项原 VJP 和 v282 实际 FP32 位移的双 SHA 均通过。随后固定幅度诊断误读了同名求解器变量，在新物理 AD、FD 和投影前停止。原生双 1，参数、缓冲区、RNG、flags 和 hooks 恢复验收通过。 [STOP 与修复收据](../../logs/c010_warm_bilateral_D3_amplitude_held_alignment_STOP_JSON_20261111_v1/closed_stop_and_repair.json)

用已存的预测幅度 P、目标幅度 T 与未中心化余弦 c，计算 R(P,c)=√(P²+T²−2PTc) 的四个标量组合。T 固定。原基点与端点公式读数均在原数值校验误差内，根区间按精确有理数向外取整。下面的变化单位均为 m/s³。 [四组标量组合及精确区间](../../logs/c010_warm_bilateral_D3_amplitude_held_alignment_STOP_JSON_20261111_v1/saved_bilateral_amplitude_alignment_arithmetic.json)

| v282 相对原基点 | 暖左跨前缀 D3 | 暖右跨前缀 D3 |
|---|---:|---:|
| 固定原幅度，只代入 v282 余弦 | +1.090255 | +0.040252 |
| 固定 v282 幅度，比较两次余弦 | +1.095004 | +0.040249 |
| 固定原余弦，只代入 v282 幅度 | -2.529933 | -0.262682 |
| 固定 v282 余弦，比较两次幅度 | -2.525184 | -0.262685 |
| 联合有限差 | -1.434929 | -0.222433 |

两手在两种固定幅度下的对齐代价均超过各自原门限。两种固定余弦下，幅度贡献均足以达到原冻结的有限改善门限。这解释了 v282 的两个标量残差如何在余弦下降时仍然降低。计算只涉及已存标量，没有重放模型；同一实际位移的一阶对齐代价仍待量化。v282 完整筛查仍有 45 项代价越门升高、10 项余弦下降。自然度、语音协调、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。

已修复诊断内部的图张量、帧索引和容差绑定。双手均通过刻意保留冲突变量的输入测试，错误前缀会被拒绝。研究及退出回读 22.625 s，本机准备 173.971 s、传输预检 5.375 s 分计，32 份 SHA。 [完整代价](../../logs/c010_warm_bilateral_D3_amplitude_held_alignment_STOP_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步用修复入口续接相同的双手一阶检验。 [修复入口](../../logs/c010_warm_bilateral_D3_amplitude_held_alignment_CPU_20261111_v2/prepare_recovery.py) [继续条件](../../logs/c010_warm_bilateral_D3_amplitude_held_alignment_STOP_JSON_20261111_v1/next_single_unit.json)
