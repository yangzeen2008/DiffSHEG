# C-010 结果与讨论 v372 · 局部残差保护的等弧速边际代价

2026-11-11，触发 UTC 2026-11-11T11:56:30.941Z。沿用 [v371](2026-11-11-c010-results-discussion-draft-v371.md) 的 GT20_std002 暖段 v329、v360 朝向保护参照、固定第 20–24 帧前臂中心与十维腕部切空间。锁定总弧速与 D3 起点 17 的 5% 额外余弦损失上限，在 47 项约束中仅将局部 D3 起点 17 的 MSE 收益斜率下限乘以 1+h。 [精确灵敏度、邻域与 109 项斜率](../../logs/c010_v329_saved_warm_right_d3_start17_frontier_constraint_attribution_JSON_20261111_v1/warm_right_d3_start17_frontier_constraint_attribution.json)

**最大共同恢复对相对收紧量 h 的右导数约 -16.4797451。** 这意味着每收紧 0.01% 的参照局部残差斜率下限，边界附近最大恢复约少 0.1648 个百分点。对本轮证书覆盖的 h=0.01% 作精确求根，共同恢复由 3.11817525% 降至 2.95328061%，减少 0.164894643 个百分点。两个端点的总弧速均等于参照。

把 10 个活跃下限写成恢复比例 t 和收紧量 h 的仿射函数。其精确 Gram 解给出方向和乘子的仿射系数，最小弧速平方为二元二次式 Q(t,h)。有理数区间内所有乘子严格为正，另 37 项有正余量，两项偏导均严格为正。最优边界是 Q(t,h) 等于参照弧速平方的根。边界导数为负的两项偏导之比。局部 MSE 行提供收紧偏导。恢复偏导的唯一活跃行是自由区 D3 起点 24 余弦，其余活跃约束共同决定方向。活跃行包括 `D3_cross_cosine_gain`、`D3_free_start21_cosine_gain`、`D3_free_start22_cosine_gain`、`D3_free_start23_cosine_gain`、`D1_start23_cosine_gain`、`frame24_forearm_orientation_Frobenius_sq_gain`、`D3_free_start24_cosine_gain`、`D1_start20_cosine_gain`、`D2_start20_cosine_gain`、`D3_start17_MSE_gain`。 5% 局部余弦上限在认证邻域内有余量。

收紧局部残差有明确的代价。沿认证边界，76 项有明确收益方向的斜率中 48 项边际提高、20 项边际降低、8 项区间含零。另 33 项预测能量变化斜率中 10 项边际升高、23 项边际降低，幅度得失依目标方向判定。上述是相对 v371 边界的切向斜率变化。v329 相对原基点仍有 31 项越门升高和 4 项余弦下降，原联合筛查失败。相对 v303 有 5 项升高、55 项下降、1 项余弦下降。相对 v322 有 6 项升高、24 项下降、14 项余弦下降。既有 94/306/30 和表情负对照保留。 [完整既有质量账本](../../logs/c010_v322_late_right_D1_active_residual_compensated_CPU_20261111_v1/readback/v329_original_and_v303_full_quality.json)

结论限于单样本、固定几何、同一支撑和一阶运动方向。有限位移、完整姿态及表情质量、自然度、语音协调、跨输入、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。表情张量按定义相同。v353 原生 STOP 与 v359 退出及恢复记录保留。

已存标量来源检查 0.203s，精确分析 8.047s，脚本编写和预检查未单独计时。远端、传输、模型调用、训练和新增有限端点均为零。 [调用与时间](../../logs/c010_v329_saved_warm_right_d3_start17_frontier_constraint_attribution_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步保持 5% 余弦上限和参照弧速，固定共同恢复 3.5%，求局部残差斜率下限需要的最小放宽量，逐段认证活跃集。 [冻结单元](../../logs/c010_v329_saved_warm_right_d3_start17_frontier_constraint_attribution_JSON_20261111_v1/next_single_unit.json)
