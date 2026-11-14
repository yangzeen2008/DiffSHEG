# C-010 结果与讨论 v371 · 局部残差保护下的等弧速恢复边界

2026-11-11，触发 UTC 2026-11-11T11:50:00.866Z。沿用 [v370](2026-11-11-c010-results-discussion-draft-v370.md) 的 GT20_std002 暖段 v329、v360 朝向保护参照、固定第 20–24 帧前臂中心、十维腕部切空间及两组 47 项斜率约束。共同恢复比例为唯一优化目标。 [两组精确证书及 109 项斜率](../../logs/c010_v329_saved_warm_right_d3_start17_residual_protected_unit_frontier_JSON_20261111_v1/warm_right_d3_start17_residual_protected_unit_frontier.json)

| D3 起点 17 额外余弦损失上限 | 等弧速最大共同恢复 | 从 v370 到边界的活跃区间数 |
|---|---:|---:|
| 5% | 3.11817525% | 1 |
| 10% | 3.11817525% | 2 |

**两组实际可达的最大共同恢复完全相同，约 3.11817525%。** 精确 KKT 活跃集追踪在 5% 组保持同一支撑，在 10% 组经历一次切换。两组在边界共享同一个最小范数二次式和同一个代数方向。根由有理数区间夹住，恢复比例区间宽小于 1e-24，根处总弧速等于参照。两组在根附近均满足全部 47 项约束。共同恢复门的系数均非负，最小范数越过根后严格超预算，因此更高目标也不可行。所有 109 项斜率按根所在区间外包。76 项有明确收益方向的斜率相对参照严格改善 21 项、严格退化 49 项，6 项持平或外包包含零。其余 33 项是预测能量变化，斜率相对参照 24 项升高、9 项降低，幅度得失须按目标方向判定。

局部 D3 起点 17 残差保护在两组边界均取等号。D3 起点 17 额外余弦损失上限在两组均有正余量。共享方向的实际额外余弦损失约 2.32551052%。从 5% 放宽至 10% 对等弧速可达恢复的净收益严格为零。相对 v370 的两个上界，实际边界分别低约 0.000693412062 和 0.0977186616 个百分点。5% 组边界活跃行是 `D3_cross_cosine_gain`、`D3_free_start21_cosine_gain`、`D3_free_start22_cosine_gain`、`D3_free_start23_cosine_gain`、`D1_start23_cosine_gain`、`frame24_forearm_orientation_Frobenius_sq_gain`、`D3_free_start24_cosine_gain`、`D1_start20_cosine_gain`、`D2_start20_cosine_gain`、`D3_start17_MSE_gain`。多项同时活跃，局部残差保护的单独边际代价留待核验。

结论限于同一输入、表示几何、固定支撑和一阶干预。保住了冻结的局部残差、跨前缀能量及姿态等斜率，完整姿态、表情质量、有限位移、实际模型效果、自然度、语音协调、跨输入、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。表情张量按定义相同。v353 原生 STOP 与 v359 退出、恢复记录保留。

v329 相对原基点仍有 31 项越门升高、4 项余弦下降，原联合筛查失败。相对 v303 有 5 项升高、55 项下降、1 项余弦下降。相对 v322 有 6 项升高、24 项下降、14 项余弦下降。既有 94/306/30 和表情负对照保留。 [完整既有质量账本](../../logs/c010_v322_late_right_D1_active_residual_compensated_CPU_20261111_v1/readback/v329_original_and_v303_full_quality.json)

已存标量来源检查 0.171s，精确分析 10.579s，脚本编写和首次检查另见时间账本。远端、传输、模型调用、训练及有限端点均为零。 [调用与时间](../../logs/c010_v329_saved_warm_right_d3_start17_residual_protected_unit_frontier_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步固定 5% 上限与原弧速，只对局部 D3 起点 17 的残差斜率下限做边际扰动，用共享活跃集认证共同恢复对该保护的单边导数。 [冻结单元](../../logs/c010_v329_saved_warm_right_d3_start17_residual_protected_unit_frontier_JSON_20261111_v1/next_single_unit.json)
