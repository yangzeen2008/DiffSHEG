# C-010 结果与讨论 v387 · 局部 D3 残差保护的独立边际作用

2026-11-11，触发 UTC 2026-11-11T13:14:02.135Z。沿用 [v386 的保护份额界](2026-11-11-c010-results-discussion-draft-v386.md)。固定同一 GT20_std002 暖右 v329、v360 对照、第 20–24 帧保骨长球面、50 nm、49% 双项放宽和两阶 1% 幅度门。只在有限必要系统中移除 D3 起点 17 局部残差下限，其余 48 项完全相同。 [两套最小值证书及活跃行](../../logs/c010_v329_saved_warm_right_at_50nm_d3_local_residual_protection_ablation_JSON_20261111_v1/warm_right_at_50nm_d3_local_residual_protection_ablation.json)

**移除该行后，第 20 帧最小弧长份额从 83.5429714% 降到 83.5243536%，只下降 0.0186177247 个百分点。** 这是同一必要系统的精确配对效应。对真实有限约束集合，利用移除后必要下界和 v377 原完整 49 项可达方向的上界，可证最小份额的下降介于 0 和 0.131051118 个百分点。移除后真实有限最小值仍未知。

两套最小投影范数均由精确有理数 KKT 认证。每套有 10 项活跃下限，乘子严格为正，解均在总弧速球内。移除残差后，进入活跃集的是 `-D2_cross_prediction_energy_change`、`D1_start20_cosine_gain`、`D3_start17_cosine_gain`，退出的是 `D2_cross_cosine_gain`、`-D3_cross_prediction_energy_change`、`D3_start17_MSE_gain`。移除后的最优点违反被删除的必要下限，缺口约 0.00174066851（归一化斜率）。活跃行切换显示保留的余弦、姿态与跨前缀能量条件可共同维持高份额。当前配对证据将 v386 的单项强制下界与该项在其它保护存在时的独立作用区分开。

低份额幅度方向在 v385 的 37 项保护失败保持。v377 在 50 nm 对原 49 项比较仍解析通过，两阶各抵消原 RMS 增量约 1.1824% 和 1.0954%。相对 v360，原 76 项有明确收益方向度量为 21 项改善、50 项退化、5 项区间含零，33 项能量变化为 24 项升高、9 项降低。原 109 项区间留存。v329 相对原基点仍有 31 项越门升高和 4 项余弦下降，原联合筛查失败。相对 v303 有 5 项升高、55 项下降、1 项余弦下降。相对 v322 有 6 项升高、24 项下降、14 项余弦下降。既有 94/306/30 和表情负对照保留。 [完整既有质量账本](../../logs/c010_v322_late_right_D1_active_residual_compensated_CPU_20261111_v1/readback/v329_original_and_v303_full_quality.json)

因果范围限于同一输入、固定几何、50 nm 及这一个下限干预。实际 FM 推理、完整姿态与表情质量、自然度、语音协调、跨输入、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。表情张量按定义相同。v353 原生 STOP、v359 退出及恢复记录保留。

已存标量来源检查 0.922s，精确分析及有界支撑提议 0.656s。脚本编写和预检查未单独计时。远端、传输、模型调用、训练和新增有限模型端点均为零。 [调用与时间](../../logs/c010_v329_saved_warm_right_at_50nm_d3_local_residual_protection_ablation_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步在这套 48 项必要系统中，分别移除自由区 D3 起点 21–24 余弦组与第 22、24 帧前臂朝向组，检验哪组更能解释残差移除后仍然偏高的弧长份额。 [冻结单元](../../logs/c010_v329_saved_warm_right_at_50nm_d3_local_residual_protection_ablation_JSON_20261111_v1/next_single_unit.json)
