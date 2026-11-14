# C-010 结果与讨论 v326 · 四项一阶核验止于资源检查函数名覆盖

2026-11-11，触发 UTC 2026-11-11T07:20:56.505Z。接续 [v325 的幅度与对齐分解](2026-11-11-c010-results-discussion-draft-v325.md)。同一 E9、t = 0.25、噪声及两种原前缀条件，复原精确 v322 并核对既有十项投影。原十项投影与 66 个逐差分标量匹配。暖右后十个 D1 差分余弦完成首项物理 AD/FD 和 VJP，检查坐标在第 25 帧，AD 与 FD 差 2.03044248e-11。随后资源检查中止，Gram 元素为 0，冻结四项联合可行性未知。 [第一项物理读数](../../logs/c010_v322_late_right_D1_angle_four_response_Gram_CPU_20261111_v1/readback/v326_new_physical_0.json)

**原生 STOP 与终态恢复判定 FAIL 保留。** 物理回执变量覆盖模块资源检查函数名，常规和终态两处调用均失败。参数、缓冲、RNG、flags、缓存和 hooks 的独立恢复字段通过，整模型哈希匹配。worker 内最后一次共享目录核验保持未知。独立 watchdog 峰值 19095117334 字节，在原上限内。 [原生 STOP](../../logs/c010_v322_late_right_D1_angle_four_response_Gram_CPU_20261111_v1/readback/terminal_lifecycle.json)

最小补丁只改回执变量名。合成夹具复现原两处失败并验证补丁后的两次调用。本轮无 Gram 或新增有限质量。v322 原基点 36 项越门升高与 5 项余弦下降、相对 v303 的 26 项越门下降、零项越门升高与 4 项余弦下降均保留。自然度、语音协调、跨样本转移、原 neural 最终 RNG/flags 和旧 U2 S 点积仍未知。 [补丁与合成复验](../../logs/c010_v322_late_right_D1_four_response_Gram_STOP_complete_JSON_20261111_v1/resource_check_shadowing_and_fixture.json)

固定主机一次，5 个原生根、31 个 G-private VJP、7 个 FK、9 个 Torch FK、10 项实际投影，2 次临时安装和 2 次恢复。双原生退出码 1/1，42 项独立 SHA。训练、ODE 与持久更新为 0。worker 50.422s、全程 54.203s、退出回读 1.297s，源准备 141.550s、传输和预检 7.656s 分记。 [资源与恢复](../../logs/c010_v322_late_right_D1_four_response_Gram_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步在新的一次性目录应用回执改名补丁，按原冻结条件完成四项物理核验和 Gram 认证。 [冻结下一单元](../../logs/c010_v322_late_right_D1_four_response_Gram_STOP_complete_JSON_20261111_v1/next_single_unit.json)
