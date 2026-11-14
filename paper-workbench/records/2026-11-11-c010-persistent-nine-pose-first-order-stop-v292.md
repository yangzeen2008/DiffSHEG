# C-010 v292 · 九项姿态一阶归因在共享计算图处停止

2026-11-11，本轮触发 UTC 2026-11-11T03:08:22.338Z。接续 [v291 五端点分析](2026-11-11-c010-results-discussion-draft-v291.md)。原 E9、t = 0.25 的两个分层与 v290 基点逐值一致。十八个表示梯度和 v290 方向、两种实际位移 SHA 均精确重现。九项局部关节 SO(3) 误差和旋转分支匹配。关节 30 的物理 AD 与中心差分偏差为无前缀 2.75e-12、GT20 5.91e-13，两者通过原容差。核验限于两层各一个物理坐标。 [逐项和物理导数](../../logs/c010_v290_persistent_nine_pose_first_order_CPU_20261111_v2/readback/pose_physical_qualification.json)

**九项合并参数 VJP 在反传时停止，一阶归因仍未知。** v290 的 D1 幅度 VJP 原是最后一次模型反传，沿用的释放标志使暖段共享图在新姿态 VJP 前释放。已把释放移至新增姿态 VJP，并依据本次两原生根的实测计数把每套 FK 的计数校验从 3 改为 4。修复通过受影响源码与调用顺序检查，待在同一固定基点验证。 [原生异常](../../logs/c010_v290_persistent_nine_pose_first_order_CPU_20261111_v2/readback/exception_metadata.json) [修复核验](../../logs/c010_v290_persistent_nine_pose_first_order_repair_CPU_20261111_v1/affected_source_review.json)

已存全 29 项一阶区间为 [-1.000017113, -1.000013474] 个门限单位，有限变化为 -0.974019432，余项区间为 [+0.025994043, +0.025997681]。这约束的是全组平均。九项和其余二十项仍缺分组一阶判定。v290 的暖右 19→20 帧 D1 幅度误差降低 0.000614389 m/s，暖右段内 D1 仍越门，完整筛查仍有 40 项越门升高、5 项余弦下降。自然度、语音协调、原 neural 最终 RNG/flags、旧 U2 S 点积仍未知。 [完整代价和已存对照](../../logs/c010_v290_persistent_nine_pose_first_order_STOP_JSON_20261111_v1/quality_cost_and_boundaries.json)

本轮 2 原生根、18 个复核 VJP、2 次物理 AD、4 次 FD，新增姿态 VJP 与投影均为 0。参数安装、训练和 ODE 调用均为 0。worker 21.141s，全程 24.797s，退出与回读 1.266s，传输与预检 6.031s 单计。原生双 1，状态完整恢复，34 SHA，旧 claim 已收束。 [退出和资源](../../logs/c010_v290_persistent_nine_pose_first_order_STOP_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步用修复后的源码和新的独立 claim 完整重建原两分层，测 v290 实际位移的九项一阶均值。后续预算尚未发出。 [下一单元](../../logs/c010_v290_persistent_nine_pose_first_order_STOP_JSON_20261111_v1/next_single_unit.json)
