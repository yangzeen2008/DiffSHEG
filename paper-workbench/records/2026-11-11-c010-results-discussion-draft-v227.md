# C-010 结果与讨论 v227：单一相似尺度解释被三个已有读出否证

2026-11-11（触发UTC2026-11-10T17:52:13.558）。接续[v226](2026-11-11-c010-results-discussion-draft-v226.md)，只读其合法JSON及绑定源码。**原成本分辨门下，冷左同34帧的跨度RMS、跨度max和D2幅度不存在共同尺度区间，Hfalse。** 本轮排除一个具体全局活动/缩放解释，不新增模型试验、候选或动作质量证据，不重开已关闭acc方向。

## 必要条件与实际证据

若预测轨迹端点满足y_t=sQx_t+b，Q为常数正交旋转、b为常平移、s>=0，则所有两点距离及每阶导数RMS同倍缩放。对跨度RMS、跨度max、D2预测RMS，这是同一个s的标准必要条件；不是新数学定理，也不充分证明真实轨迹拟合。

本轮固定no_prefix/LeftHand/all34，D2为同一34帧形成的32个15Hz stencil。原输入/目标/时间/坐标身份一致，GT和GT侧不变。三个允许区间来自[(after−g)/before,(after+g)/before]，g严格取原实现1e-5+1e-4|baseline绝对误差|。这里是保存幅度读出在原成本分辨门下的一致性测试；不是把guard当作物理FK舍入界，也不是对未舍入轨迹作误差定理。逐字段核对prediction_RMS与对应world raw、absolute_error和GT侧，防止把C向量残差或raw本身代入guard。

| 保存幅度 | after/before的Float区间 | 允许尺度Float区间 |
| --- | --- | --- |
| 空间跨度RMS | [.9986229650256551,.9986229650256553] | [.9986078348129911,.9986380952383193] |
| 空间跨度max | [1.0000116117136002,1.0000116117136006] | [1.0000089625994701,1.0000142608277307] |
| D2预测RMS | [.9622904453841852,.9622904453841854] | [.9622167294822127,.9623641612861579] |

共同区间的下界至少1.0000089625994701，上界至多.9623641612861579，交集为空。独立80Decimal和exact Fraction同意该分类；Float包住Decimal/Fraction端点。跨度RMS下降而max上升的方向矛盾本身也排除同一尺度，D2给出更大的差异。这只反驳“一个固定相似变换足以解释这个新acc响应”的命题，不排除非均匀时间/空间重分布、其它姿态或幅度机制，也不声称历史FM问题只有一个原因。

另认证一个抽象三比例问题：r_i=after_i/before_i，最小max_i|s/r_i−1|等于(rmax−rmin)/(rmax+rmin)。本例相对端点幅度误差区间[.019222915347295838,.019222915347295845]，约1.9223%；闭式sstar约.980788473155317，只是三项幅度近似问题中的标量，不是轨迹拟合、实际参数修正或值得再试的候选。计算无优化器/扫描。4个有理/角色例验证相似变换距离平方与D2齐次性、共同/矛盾区间、已知1/3 minimax和raw-guard角色拒绝。[三个原回执](../../logs/c010_acc_scale_certificate_JSON_CPU_20261111_v1/readback/observable_01.json)、[交集](../../logs/c010_acc_scale_certificate_JSON_CPU_20261111_v1/readback/scale_intersection.json)、[minimax](../../logs/c010_acc_scale_certificate_JSON_CPU_20261111_v1/readback/relative_minimax_certificate.json)、[完整结果](../../logs/c010_acc_scale_certificate_JSON_CPU_20261111_v1/readback/result.json)。

## 减少的不确定性与全部代价

已减少的是“v226的D2改善和幅度退化能否仅用一个全局活动尺度解释”的不确定性。旧−acc129DOWN33UP22非零UNRES122EXACT/raw42UP/cos2DOWN仍完整保留，固定方向/半径仍关闭；本轮没有改善这些退化，也未测自然度、协调或泛化。

0模型/数组/数值模块/AD/FK/FD/solver/参数候选/训练/持久更新。3观测证书、1交集、1minimax、4有理角色例；四份审查/30source/8dependency/8gate负fixture前置。新CPU30whole24worker6exitsoft20forecast8，实际whole3.265、worker1.000、独立退出1.187秒。本机源准备/审查wall188.954秒，包含初始pin/noactive1.625秒、不重复相加；传输/preflight1.844秒另计。后续本机协调发布未全计时且非零，没有本地执行科学数值内核。

输入391,382 B含绑定JSON/源码，17输出16,818 B；peakRSS27,701,248/final27,705,344 B，worker family18,846,675,652/外部18,846,240,655 B不同范围分列。CPU1/RSS256MiB/input2/output2单1MiB/family32/freeRAM16/disk48/传输preflight180守门保持。PythonRNG未变、无数值模块、最终资源PASS、两次family扫描，类型化恢复/一次发布COMPLETE/native双0/noalive17SHA。

7329条旧绑定、完整收益退化/IAT/v5/闭路线/STOP/claim/SHA及未知计数保持，原neural最终RNGflags、自然度协调未知不变；不改默认推理/用户文件/旧权重数据，无Git提交推送。[范围与限制](../../logs/c010_acc_scale_certificate_complete_JSON_20261111_v1/similarity_scope.json)、[账本](../../logs/c010_acc_scale_certificate_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_acc_scale_certificate_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步

`NATIVE_SPAN_SHAPE_ACC_TANGENT_CONFLICT_ZERO_UPDATE`：把已有有限现象接到新的局部形状成本。定义S=冷左同34帧pairmax/pairRMS−GT对应比率，基点RMS under/max over使S>0。检验gAcc·gS是否严格负，即−gAcc一阶上是否使这个尺度不变的跨度形状误差更坏；不同于再试acc参数步。比率梯度是普通max/RMS梯度组合，不声称新架构或突破已关闭空间的可行性。

新单元保持原两基点/9标量和acc SHA控制，首次求gS；对受影响S几何作原SciPy/Torch parity、唯一maxpair[1,33]及固定物理AA坐标AD/FD资格，最多2Gprivate VJP+1物理AA AD、3dot、SciPy2Torch4/FD2，0参数候选/训练/ODE。H仅关乎该冻结点的表示FP32梯度投影，不是联合质量。实现、受影响资格、实际测量、恢复和退出在同一新单元完成；拟新180whole150worker15exit及原模型资源上限，当前未启动，不继承余额，所有旧方向/未知保持。详见[唯一下一单元](../../logs/c010_acc_scale_certificate_complete_JSON_20261111_v1/next_single_unit.json)。
