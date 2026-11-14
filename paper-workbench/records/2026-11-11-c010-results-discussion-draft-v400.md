# C-010 结果与讨论 v400 · 有限指标的逐帧依赖

2026-11-11，触发 UTC 2026-11-11T14:11:33.246Z。沿用 [v399 的固定早段对照](2026-11-11-c010-results-discussion-draft-v399.md)。读取 v359 已绑定的差分评估源码、窗口标量与 v380 曲率实现。位置输入为 15 fps 的右腕世界坐标，以下均为零基帧号。 [帧依赖审计](../../logs/c010_v329_saved_warm_right_finite_metric_frame_support_audit_JSON_20261111_v1/warm_right_finite_metric_frame_support_audit.json)

| 指标 | 差分起点 | 原始输入帧 | 本对照可编辑输入帧 |
|---|---|---|---|
| D2_cross_prediction_energy_change | 18、19 | 18、19、20、21 | 20、21 |
| D3_free_start22_cosine_gain | 22 | 22、23、24、25 | 22、23、24 |
| D2_free_start24_cosine_gain | 24 | 24、25、26 | 24 |
| D3_free_start21_cosine_gain | 21 | 21、22、23、24 | 21、22、23、24 |
| D3_free_start24_cosine_gain | 24 | 24、25、26、27 | 24 |

每阶差分只读从起点到起点加阶数的连续位置。预测能量 (E)、固定目标能量 (T) 和目标点积 (C) 都只对表中的差分向量取均值。余弦为 (C / \sqrt{ET})，其中 (E) 也从同一差分窗口计算。v380 验证了 50 nm 路径上的非零归一化下界。骨长约束逐帧作用，前两帧的归一化切向分量在 v392、v395、v399 精确相同。因此，**任意只改第 22–24 帧的有限扰动都保持 D2 跨窗能量和 RMS 精确相同**。v395、v399 原账本中相对 v392 的 D2 能量差区间含零，保留这些区间并补充源码蕴含的精确零。 [v359 差分、聚合和归一化源码](../../logs/c010_v329_right_sphere_release24_CPU_20261111_v1/worker.py#L3085) · [v380 曲率与分母检查](../../logs/c010_v329_saved_warm_right_at_effect_scale_protected_amplitude_screen_JSON_20261111_v1/analysis.py#L165)

**D3 起点 22 余弦收益与 D2 起点 24 余弦代价只共享一个可编辑输入帧，即第 24 帧。** D2、D3 起点 24 余弦在这组干预中都只读第 24 帧的变化。固定该帧即可保持两者，D3 起点 22 余弦仍可受第 22、23 帧影响。源代码证明输入依赖，有限代价的必要性来自 v398/v399 的约束证书。v394 的支持外一阶项也全部精确为零。

v399 同时保留 45 项、通过 D2 相对能量和两个绝对 1% RMS 门。D2、D3 分别回收原 RMS 增量的 [1.18184038, 1.18184803]% 和 [1.12536842, 1.12538051]%。D2 起点 24 余弦最小让步仍为 [3.0952984e-10, 1.4536655e-09]，两个 D3 释放项与原 D3 起点 22 门的失败保留。表情张量按定义相同，v399 全部 109 项区间与既有 94/306/30、v329/v303/v322 比较保留。 [完整质量与代价账本](../../logs/c010_v329_saved_warm_right_at_50nm_minimum_D2_start24_concession_JSON_20261111_v1/warm_right_at_50nm_minimum_D2_start24_concession.json)

结论限于该输入的解析几何与冻结窗口。实际 FM 推理、完整姿态与表情质量、自然度、语音协调、跨输入、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。v353 原生 STOP、v359 退出及恢复记录保留。

已存来源核对 0.297s，源码和标量依赖分析 1.672s。脚本编写和预检查未单独计时。远端、传输、模型调用、训练和新增有限模型端点均为零。 [调用与时间](../../logs/c010_v329_saved_warm_right_finite_metric_frame_support_audit_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步用 v392/v399 的已存有限矩，检验 D3 起点 22 余弦收益主要来自目标点积还是预测范数变化，同时量化 D2 起点 24 的同类代价。 [冻结单元](../../logs/c010_v329_saved_warm_right_finite_metric_frame_support_audit_JSON_20261111_v1/next_single_unit.json)
