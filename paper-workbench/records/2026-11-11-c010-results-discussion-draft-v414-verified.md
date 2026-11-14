# C-010 结果与讨论 v414 · 两帧联合切向仍受余弦保护约束

2026-11-11，触发 UTC 2026-11-11T15:18:34.316Z。沿用 [v413 的单帧局部响应](2026-11-11-c010-results-discussion-draft-v413.md)。固定 GT20_std002 暖右样本的 v409 第 20、21、24 帧和第 22–23 帧合计平方速度。允许第 22–23 帧在该残余范数球的三维切空间中联合变化。审计两项相邻 D3 余弦及三项已恢复保护的基点 Gram 一阶响应。 [精确正权依赖证书](../../logs/c010_v329_saved_warm_right_frame22_23_joint_ascent_with_repairs_tangent_JSON_20261111_v2/warm_right_frame22_23_joint_ascent_with_repairs_tangent.json)

**即使同时调第 22–23 帧，只要两项起点 23 余弦响应保持非负，D3 起点 21、22 就无法共同严格上升。** 四个残余梯度的严格正权组合精确等于 v409 的范数球法向量。投影到切空间后，加权和严格为零。两个待提高的指标均有正权，所以两项同时为正、两项保护均非负会与零和矛盾。第 22 帧前臂朝向梯度已审计，排除证书不需要这项保护。

| 证书使用的行 | 正权区间（原 Gram 行尺度） |
|---|---:|
| D3_free_start21_cosine_gain | [0.253654257, 0.253654257] |
| D3_free_start22_cosine_gain | [0.180142229, 0.180142229] |
| D1_start23_cosine_gain | [0.551445445, 0.551445445] |
| D3_free_start23_cosine_gain | [0.423867214, 0.423867214] |

四个权重写成同一根号的线性组合，常数部分和根号部分分别精确复原 v409 法向量，符号以有理区间验证。该判定证伪冻结的基点 Gram 切向假说。50 nm 解析端点的完整五行局部可行性仍待判定。v412 已认证的两条路径间起点 21 上升和起点 22 下降保留。

v409、v411 的完整质量仍为 45 项通过、4 项失败。v411 通过 D2 相对能量及两个绝对 1% RMS 门，D2、D3 分别回收原 RMS 增量的 [1.18184038, 1.18184803]% 和 [1.12539221, 1.1254043]%。第 20 帧份额约 79.999999%。两方向的 109 项区间、起点 21 让步和固定第 24 帧代价沿用原账本。 [v411 完整质量](../../logs/c010_v329_saved_warm_right_fixed_frame24_minimum_D3_start21_concession_JSON_20261111_v1/warm_right_fixed_frame24_minimum_D3_start21_concession.json)

结论限于同一样本、固定窗口及基点 Gram 梯度。既有 94/306/30 与 v329/v303/v322 比较保留。表情张量按定义相同。实际 FM 推理、完整姿态与表情质量、自然度、语音协调、跨输入、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。v353 原生 STOP、v359 退出及恢复记录保留。

首次独立复核发现切空间 Gram 表把纯常数误写成含根号项的系数对。已修正并复核全表，排除结论由独立的法向量重构证书给出。 [首次发布记录](../../logs/c010_v329_saved_warm_right_frame22_23_joint_ascent_with_repairs_tangent_JSON_20261111_v1/final_state.json)

已存来源核对 0.468s，精确投影和依赖分析 11.235s。脚本编写和预检查未单独计时。远端、传输、模型调用、训练和新增有限模型端点均为零。 [调用与时间](../../logs/c010_v329_saved_warm_right_frame22_23_joint_ascent_with_repairs_tangent_JSON_20261111_v2/all_cost_time_and_calls.json)

唯一下一步界定 50 nm 端点梯度相对基点 Gram 的变化，检验这四行的正权依赖在有限端点的一阶导数上是否仍成立。 [冻结单元](../../logs/c010_v329_saved_warm_right_frame22_23_joint_ascent_with_repairs_tangent_JSON_20261111_v2/next_single_unit.json)
