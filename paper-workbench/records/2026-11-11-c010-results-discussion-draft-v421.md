# C-010 结果与讨论 v421 · 相对原基点，幅度改善可掩盖右手 D1 残差退化

2026-11-11，触发 UTC 2026-11-11T15:51:04.824Z。按 v420 冻结单元读取 v322、v329 各自的 original30 与 original306。60 个读出复核了两道原门、目标和差分起点。两个端点的 30 个原基点向量矩逐字段相同。无前缀全窗和自由段有 12 个重复条目，去重后保留 48 个端点与支持比较。 [v420](2026-11-11-c010-results-discussion-draft-v420.md) · [全部读出及源 SHA](../../logs/c010_v329_saved_native_amplitude_proxy_original_baseline_audit_JSON_20261111_v1/amplitude_proxy_original_baseline.json)

**冻结假说得到支持。** 去重后有 3 个向量残差越门升高条目被幅度上升门漏掉，且这 3 项幅度误差均越门下降。它们全属右手 D1。v322 与 v329 共享无前缀右手全窗 D1 的原基点与差分支持。另有 4 项只有幅度门越门升高，其中 3 项向量残差未定，1 项向量残差反而越门下降。相对原基点，v322 的 3 个向量残差越门升高中幅度门只识别 1 个，v329 的 1 个向量残差越门升高也未识别。

| 比较 | 条目 | Δ幅度绝对误差 | Δ向量残差 RMS | 幅度门 / 残差门 | 预测 RMS 对 ΔMSE 的贡献 | 余弦对 ΔMSE 的贡献 |
|---|---|---:|---:|---|---:|---:|
| original→v322 | no_prefix/RightHand/all34/derivative1 | -0.000113104337 | +9.37325587e-05 | DOWN / UP | +9.29903544e-06 | +2.96838889e-05 |
| original→v322 | GT20_std002/RightHand/free_internal/derivative1 | -0.000145995339 | +7.63727191e-05 | DOWN / UP | -1.38296441e-06 | +4.26842618e-05 |
| original→v329 | no_prefix/RightHand/all34/derivative1 | -0.000113563728 | +6.32555365e-05 | DOWN / UP | +9.334696e-06 | +1.69710523e-05 |
| original→v322 | no_prefix/RightHand/all34/derivative3 | +0.0248646446 | +0.000694134645 | UP / UNRESOLVED | +4.78796639 | -4.64803939 |
| original→v322 | GT20_std002/RightHand/free_internal/derivative2 | +0.00192061252 | +6.78372381e-05 | UP / UNRESOLVED | +0.0146079028 | -0.013910301 |
| original→v329 | no_prefix/RightHand/all34/derivative2 | +0.00110734294 | +0.000278842269 | UP / UNRESOLVED | +0.00712693096 | -0.00493950457 |
| original→v329 | GT20_std002/RightHand/free_internal/derivative2 | +0.000374496359 | -0.00182746926 | UP / DOWN | +0.00284752999 | -0.0216367825 |

RMS 与 MSE 单位分别为 m/s 的相应阶次及其平方。固定目标 RMS，平均两种标量交换顺序，重构的 MSE 变化在源舍入容差内闭合。3 个漏报条目的余弦变差贡献都大于预测 RMS 贡献的绝对值。无前缀右手 D1 的预测 RMS 向目标靠近，但在当前余弦下，预测 RMS 变化本身也推高向量残差。仅降低单向幅度上升阈值无法捕获这 3 项，因为其幅度误差变化均为负。后一端点暖右自由段 D2 则在幅度误差越门升高时由余弦改善取得向量残差越门下降。幅度误差是独立代价，幅度单独越门也应保留。

证据限于同一输入、两个重叠前缀条件和两个已存参数端点。原筛查继续保留姿态、幅度、表情、原损失与全部代价。v322、v329 相对原基点的 306 项中分别有 36、31 项越门升高，分别有 5、4 项余弦下降，两个端点的原联合筛查均失败。自然度、语音协调、跨样本转移、原 neural 最终 RNG/flags 和旧 U2 S 点积仍未知。 [v322 完整原结果](2026-11-11-c010-results-discussion-draft-v322.md) · [v329 完整原结果](2026-11-11-c010-results-discussion-draft-v329.md)

本机来源核对 0.015s，算术核对 0.016s。脚本编写未单独计时。远端、传输、模型调用、训练与新有限端点均为零。

唯一下一步在 7 个门控分歧条目上，固定各端点预测 RMS，计算满足原向量残差上升门所需的最小余弦，检验方向恢复在标量几何上是否足够，并核对已实现的 v322→v329 变化消除了多少缺口。 [冻结下一单元](../../logs/c010_v329_saved_native_amplitude_proxy_original_baseline_audit_JSON_20261111_v1/next_single_unit.json)
