# C-010 结果与讨论 v416 · 原生 D2/D3 读出的幅度与方向分解

2026-11-11，触发 UTC 2026-11-11T15:30:04.497Z。回到已存 v329 原生参数状态读出。使用 [v329 的 30 项向量矩和 306 项比较](../../logs/c010_v322_late_right_D1_active_residual_compensated_CPU_20261111_v1/readback/v329_original_and_v303_full_quality.json)，在相同目标与支持下核对原基线、v303、v322 三组比较。每组主支持为 8 个 all34 D2/D3 行。free_internal 是同一读出的嵌套核对。 [完整分解及原门控分类](../../logs/c010_v329_saved_native_D2_D3_amplitude_alignment_component_audit_JSON_20261111_v1/native_D2_D3_amplitude_alignment_component_audit.json)

**冻结支持内没有出现预测 RMS 下降却方向退化的行。** 相对原基线的 6 个 all34 RMS 下降行都同时提高余弦并降低方向残差项。匹配的 v303、v322 对照和 free_internal 核对也没有反例。这一结果排除了当前表内的预设反例，证据范围限于已记录的行。

| 比较基线 | all34 RMS 下降 | 其中方向退化 | free_internal RMS 下降 | 其中方向退化 |
|---|---:|---:|---:|---:|
| original | 6/8 | 0 | 5/8 | 0 |
| v303 | 8/8 | 0 | 8/8 | 0 |
| v322 | 4/8 | 0 | 4/8 | 0 |

逐行核对 (MSE=(P-T)^2+2PT(1-c))，其中 (P,T) 为预测与目标 RMS，(c) 为未中心化余弦。源 MSE 重构均在各行保存的浮点容差内。原基线下，无前缀右手 all34 的 D2、D3 原始 RMS 读出反而上升，同时余弦提高。D2 幅度项变化为 0.00384736169，方向项为 -0.0016599353，总残差读出增加 0.00218742639。原 306 分类确认 D2 RMS 上升，总残差方向未定。D3 幅度项增加 0.832497434，方向项下降 -4.73730228，总残差下降 -3.90480485。原 306 分类确认 D3 总残差下降，RMS 上升仍属未定。两阶分别使用各自原单位。原基线 warm right 的 free_internal D2 同样出现原始 RMS 上升与余弦改善。

保留每组 306 分类、30 项余弦、原始姿态、表情和原损失方向，以及 v415 的 50 nm 局部排除。v409、v411 各自仍有 45 项通过、4 项失败，两方向各 109 项区间保留。既有 94/306/30、v329/v303/v322 的门控失败与未知计数仍沿用原账本。原生参数状态读出和 v415 解析方向的证据范围各自适用。自然度、语音协调、原 neural 最终 RNG/flags 与旧 U2 S 点积仍未知。v353 原生 STOP、v359 退出及恢复记录保留。 [v415 解析结论](2026-11-11-c010-results-discussion-draft-v415.md)

已存来源核对 0.078s，分解与同支持核对 0.016s。脚本编写和预检查未单独计时。远端、传输、模型调用、训练和新增有限模型端点均为零。 [调用与时间](../../logs/c010_v329_saved_native_D2_D3_amplitude_alignment_component_audit_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步核对同一暖右样本相对 v322 的 all34 与跨前缀残差，检验总窗口改善是否掩盖跨窗代价，并核查模板起点是否支持加权拼接。 [冻结单元](../../logs/c010_v329_saved_native_D2_D3_amplitude_alignment_component_audit_JSON_20261111_v1/next_single_unit.json)
