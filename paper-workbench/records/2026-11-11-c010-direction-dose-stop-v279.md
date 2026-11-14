# C-010 v279 · 暖右跨前缀 D3 归因运行停止与修复

2026-11-11，本轮触发 UTC 2026-11-11T01:32:50.796Z。接续 [v278 有限步](2026-11-11-c010-results-discussion-draft-v278.md)。原固定 E9、t=.25、两种前缀的原生基点和 13 个既有 VJP 已执行。精简代码时漏掉旧容差配置的读取，运行在 `old_plan` 未定义处停止。暖右跨前缀的物理 AD、FD、新 VJP 和两个实际位移投影均未执行，方向与步长归因仍未知。 [STOP 与修复收据](../../logs/c010_warm_right_D3_crossing_direction_dose_STOP_JSON_20261111_v1/closed_stop_and_repair.json)

已恢复同一份旧配置绑定，逐值核验原有 8 项容差，并用一项篡改值验证原保护确实拒绝。恢复版只加回一条受 SHA 绑定的读取，指标、对照与资源上限沿用已冻结方案。验证覆盖受影响的读取和容差门，属于工程证据。 [修复后准备入口](../../logs/c010_warm_right_D3_crossing_direction_dose_CPU_20261111_v2/prepare_recovery.py)

已存两次实际步长的舍入值之比为 1.018967433。由 `(λ−1)·g·δ275` 可得，步长项要达到原门限 0.014006280 m/s³，v275 在暖右跨前缀 D3 上的一阶投影需约为 +0.738438 m/s³。若单独达到已存有限增量 +0.830479 m/s³，所需投影约 +43.784494 m/s³。现有有限端点无法确定这项投影，认证步长比仍待右手诊断。 [现有读数的代数推导](../../logs/c010_warm_right_D3_crossing_direction_dose_STOP_JSON_20261111_v1/saved_norm_threshold_arithmetic.json)

v278 的局部收益和完整质量失败保留，49 项越门升高、11 项余弦下降。自然度、语音协调、原 neural 最终 RNG/flags 和旧 U2 S 点积仍未知。本轮研究加退出回读 16.969 s，准备 241.654 s，传输预检 5.719 s。原生双退出码 1，状态恢复通过，28 个输出 SHA 回读通过。 [完整代价](../../logs/c010_warm_right_D3_crossing_direction_dose_STOP_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步从修复后的入口完成同一个暖右归因单元，按新的一次性 claim 执行。当前已关闭本轮运行。 [继续条件](../../logs/c010_warm_right_D3_crossing_direction_dose_STOP_JSON_20261111_v1/next_single_unit.json)
