# C-010 结果与讨论 v380 · 50 nm 通过幅度门，完整保护仍待判定

2026-11-11，触发 UTC 2026-11-11T12:35:31.583Z。沿用 [v379 的必要剂量](2026-11-11-c010-results-discussion-draft-v379.md) 与 [v377 的保护方向](2026-11-11-c010-results-discussion-draft-v377.md)。固定同一 GT20_std002 暖右 v329、第 20–24 帧保骨长球面、v360 等弧长参照、50 nm、49% 双项放宽及原 47 项比较。另加两阶各回收 v329 相对 v322 的原 RMS 幅度增量 1% 的绝对条件。 [49 项约束和 109 项有限区间](../../logs/c010_v329_saved_warm_right_at_effect_scale_protected_amplitude_screen_JSON_20261111_v1/warm_right_at_effect_scale_protected_amplitude_screen.json)

**v377 方向在 50 nm 的解析区间中通过两阶 1% 幅度门。47 项保护有 37 项通过、10 项未定。** D2、D3 分别抵消原增量的 [1.18241984, 1.18242749]% 和 [1.09535395, 1.09536604]%，幅度仍高于 v322。未定的 10 项是 `D3_cross_cosine_gain`、`D3_free_start21_cosine_gain`、`D3_free_start22_cosine_gain`、`D3_free_start23_cosine_gain`、`D1_start23_cosine_gain`、`frame24_forearm_orientation_Frobenius_sq_gain`、`D3_free_start24_cosine_gain`、`D1_start20_cosine_gain`、`D2_start20_cosine_gain`、`D3_start17_MSE_gain`。

| 系统 | 精确结果 |
|---|---|
| 有限必要下限 | 最小弧速约为参照的 0.998647613 倍 |
| 一阶下限 | 最小弧速约为参照的 0.999987549 倍 |
| 逐项最坏余项构造的有限充分下限 | 正权重的 11 行和为零，加权下限为 +5.79571171e-05，仿射系统不可行 |

必要和一阶系统均有精确 KKT 最小范数证书，且 v377 原代数方向在参照弧速满足这两组下限。有限充分系统同时预留每项最坏二阶余量。它的分离证书只排除了这一组同时预留的保守下限，实际有限可行性仍未定。证书中的三项主要余量来自 `D1_start23_cosine_gain`、`D3_free_start23_cosine_gain`、`D3_free_start22_cosine_gain`。若其它行余量保持，仅缩小这三项，要使当前分离证书失效，三项加权余量至少要减少约 96.5459037%。这只是该证书的诊断，仍须核对实际有符号曲率。

同剂量相对 v360，76 项有明确收益方向的度量中 21 项改善、50 项退化、5 项区间含零。33 项预测能量变化中 24 项升高、9 项降低、0 项区间含零，幅度得失依目标方向判定。v329 相对原基点仍有 31 项越门升高和 4 项余弦下降，原联合筛查失败。相对 v303 有 5 项升高、55 项下降、1 项余弦下降。相对 v322 有 6 项升高、24 项下降、14 项余弦下降。既有 94/306/30 与表情负对照保留。 [完整既有质量账本](../../logs/c010_v322_late_right_D1_active_residual_compensated_CPU_20261111_v1/readback/v329_original_and_v303_full_quality.json)

因果范围限于这一输入、固定几何和两个保骨长解析方向。未生成或测量新轨迹。完整姿态及表情质量、实际 FM 推理、自然度、语音协调、跨输入、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。表情张量按定义相同。v353 原生 STOP、v359 退出及恢复记录保留。

已存标量来源与统一曲率检查 1.016s，精确分析 8.562s。浮点求解只用于提议支撑，结论以有理数证书为准。脚本编写与预检查未单独计时。远端、传输、模型调用、训练和新增有限模型端点均为零。 [调用与时间](../../logs/c010_v329_saved_warm_right_at_effect_scale_protected_amplitude_screen_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步在同一 50 nm 比较中优先核验三项最大余量的有符号余弦曲率，确认已存标量能判定哪些有限保护。 [冻结单元](../../logs/c010_v329_saved_warm_right_at_effect_scale_protected_amplitude_screen_JSON_20261111_v1/next_single_unit.json)
