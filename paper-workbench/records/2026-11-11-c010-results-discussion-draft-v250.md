# C-010 结果与讨论 v250 · 暖左 D2/D3 幅度与对齐分解

2026-11-11，本轮触发 UTC 2026-11-10T22:20:17.708Z。接续 [v249](2026-11-11-c010-results-discussion-draft-v249.md)。

固定主机 192.168.50.158 上的一次只读运行完成 8 条源读数身份与闭合检查、6 组配对闭合检查和 5 组有理数夹具。最后一道继承核验触发 InheritedU3U2Regressions。v248 的 UP 和 NEGATIVE 字段保存的是读数键名单，本轮程序直接把名单和整数 41、14 比较。我核验了原文件 SHA、两份名单的类型、唯一性和实际长度 41、14，以及关闭标记。最终为 typed STOP，6 格符号假说仍待验证。 [STOP 和根因](../../logs/c010_warm_left_mag_align_STOP_complete_JSON_20261111_v1/magnitude_alignment_STOP_scope.json)

令 P₀ > P₁ > 0 为预测 RMS，T > 0 为共同目标 RMS，δc = c₀ − c₁ > 0 为余弦降幅，eᵢ 为已存 MSE 减去用已存 RMS 与余弦重构的 MSE。对固定窗口和固定阶次，重构 MSE 的变化为 ΔF = −(P₀−P₁)(P₀+P₁−2Tc₀) + 2TP₁δc。

重构 MSE 严格下降恰好要求 δc < (P₀−P₁)(P₀+P₁−2Tc₀)/(2TP₁)。已存 MSE 的判据在同一阈值的分子再减去 e₁−e₀。阈值小于或等于零时，任何严格的余弦下降都会使对应 MSE 无法下降。这是有限代数条件。暖左的 14 个自由帧只提供 D2 的 12 个差分及 D3 的 11 个差分，三负步共享基点，阶次量纲分别为 m²/s⁴ 和 m²/s⁶。

v249 的不利一阶投影只适用于暖左 D2 和 U3。该组旧读数的幅度和残差收益与余弦退化并存。U3 相对 U2 的完整 306 指标仍有 41 项越过原门限上升，30 项余弦中有 14 项下降。旧姿态、幅度、表情及其它代价沿用原账本。自然度、协调、原 neural 最终 RNG/flags 与 U2 独立 S 点积保持未知。 [既有证据与边界](../../logs/c010_warm_left_mag_align_STOP_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

总计 3.563s，worker 1.000s，独立退出和回读 1.203s。准备 wall 约 176.934s，含主机探针 1.625s，传输及预检 3.047s 单计。worker 与启动器退出码均为 1，无强制停止或残留，状态恢复通过，独立回读 12 个文件并核对 SHA。模型、数组、AD/FK/FD、新点积、训练和持久更新均为 0。 [调用与资源账本](../../logs/c010_warm_left_mag_align_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步是在新根中用绑定的 v248 名单验证共享的元数据适配器，预检通过后执行同一冻结的六格对照。v250 的 STOP、claim 和退出码保留，预算已关闭。 [下一单元](../../logs/c010_warm_left_mag_align_STOP_complete_JSON_20261111_v1/next_single_unit.json)
