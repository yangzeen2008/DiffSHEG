# C-010 结果与讨论 v316 · 八维有限修正止于中点求解，循环维数修复已验证

2026-11-11，触发 UTC 2026-11-11T06:19:55.451Z。沿用 [v315 八项一阶约束](2026-11-11-c010-results-discussion-draft-v315.md)，在固定主机上重建并临时安装精确 v303，复现两种原前缀条件的八个局部梯度 SHA。恢复原状态后，八维中点求解在精确残差检查处触发 STOP，未构造或安装修正。 [原生退出](../../logs/c010_v303_cold_max_warm_span_D3_eight_finite_CPU_20261111_v1/readback/terminal_lifecycle.json)

八维实现的消元与回代仍各有一个五维循环上界。独立合成八维正定矩阵复现同一异常。补丁将两个上界与外层迭代统一为实际右端维数，1、5、8 维合成矩阵均通过精确解与正主元检查。测试覆盖求解器源代码。冻结真实矩阵上的修正、八项实际投影、两个半径及单次有限端点仍待验证。 [修复证据](../../logs/c010_v303_cold_max_warm_span_D3_eight_finite_STOP_complete_JSON_20261111_v1/midpoint_failure_and_fixture.json)

本轮无新增动作质量结果。v315 的局部一阶可行性证书保留，v303 相对原基点仍有 36 项越门升高和 5 项余弦下降。自然度、语音协调、跨样本转移、原 neural 最终 RNG/flags、旧 U2 S 点积，以及 v308 未发布的原生判定和冷段唯一最大帧对仍为未知。

固定主机一次，4 个原生根、28 个 G-private VJP、6 个 FK、6 个 Torch FK、一次临时 v303 安装与完整恢复、一次中点求解尝试，合格求解和实际投影均为 0。双原生退出码为 1，37 项独立 SHA 回读通过，训练、ODE、持久更新和新增有限端点均为 0。worker 36.562s，全程 40.203s，退出回读 1.297s，源准备 135.074s、传输和预检 7.469s 分记。 [资源及恢复](../../logs/c010_v303_cold_max_warm_span_D3_eight_finite_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步在新一次性目录应用经核验的维数补丁，完成同一冻结假说的舍入与安装前认证。合格后测一个有限端点，保留原基点与 v303 双对照和全部质量代价门限。v316 的 STOP 和 claim 留档。 [冻结下一单元](../../logs/c010_v303_cold_max_warm_span_D3_eight_finite_STOP_complete_JSON_20261111_v1/next_single_unit.json)
