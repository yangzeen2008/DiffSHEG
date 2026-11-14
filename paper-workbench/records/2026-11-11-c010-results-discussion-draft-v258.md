# C-010 结果与讨论 v258 · D3 奇位移 JVP 的技术停止

2026-11-11，本轮触发 UTC 2026-11-10T23:15:48.617Z。接续 [v257 向量中点分析](2026-11-11-c010-results-discussion-draft-v257.md)。

固定主机一次运行在 JVP 前触发 typed STOP。两次原生基点与原 9 分量、306 代价精确一致，七组表示梯度 SHA、范数、None 名单相同。重建几何中的权重、剂量、范数和方向 SHA 写入 JSON 后逐字段匹配 v256。失败来自程序直接比较内存中的 roles、protected 元组与旧 JSON 名单。0 次实际正负位移重建、0 个坐标 VJP、0 个向量 JVP，5% 能量假说保持未知。 [STOP 证据](../../logs/c010_common_D3_odd_JVP_STOP_complete_JSON_20261111_v1/odd_JVP_STOP_scope.json)

对真实 v256/v258 元数据执行了适配器检查。只接受两个固定顺序字段的元组或名单，规范化后要求剩余几何、数值类型和 SHA 精确匹配。调换角色、删除保护项、改剂量类型和改方向哈希四个反例均拒绝。原 worker、claim 和 STOP 保留。 [适配器资格](../../logs/c010_common_D3_odd_JVP_CPU_20261111_v1/geometry_alias_adapter_receipt.json)

两项已有标量投影可以给向量 JVP 能量一个下界。用同一 RMS 内积，令 P 是基点预测 RMS、c 是预测与目标余弦、r 是奇位移的 RMS 一阶响应、l 是其对齐损失 1−cos 的一阶响应。JVP 在预测单位向量上的分量为 r，在目标向量对预测方向正交化后的单位向量上的分量为 −Pl/√(1−c²)。当 |c|<1，能量至少为 r² + P²l²/(1−c²)。两方向之外的向量能量仍未知，这个下界无法代替全 33 坐标测量。此处未做新的数值评估或有限归因。

v256 的暖左 D2/D3 对齐收益与幅度继续偏高、D3 向量 MSE 上升并存。下降臂完整质量仍失败，75 项代价越门上升、9 项余弦下降。旧姿态、幅度、表情和协调证据沿用原账本，原 neural 最终 RNG/flags、自然度、语音协调与旧 U2 S 点积保持未知。 [成本与边界](../../logs/c010_common_D3_odd_JVP_STOP_complete_JSON_20261111_v1/quality_cost_and_boundaries.json)

总计 15.109s，worker 11.828s，独立退出与回读 1.219s。准备 129.784s，含探针 1.640s，传输与预检 4.672s 单计。完整状态恢复，原生双退出码 1，无残留，23 项 SHA 匹配。0 安装、端点评分、训练或持久更新。 [调用与资源](../../logs/c010_common_D3_odd_JVP_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)

唯一下一步在新根绑定同一已核验的适配器，保持原 33 坐标 JVP、位移 SHA 门、标量闭合和 5% 判据，完成一次固定对照。v258 的预算已关闭。 [下一单元](../../logs/c010_common_D3_odd_JVP_STOP_complete_JSON_20261111_v1/next_single_unit.json)
