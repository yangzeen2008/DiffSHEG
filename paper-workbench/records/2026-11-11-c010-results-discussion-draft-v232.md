# C-010 结果与讨论 v232：冷左形状下降对暖Acc存在直接局部冲突

2026-11-11，触发UTC2026-11-10T19:00:14.625Z。接续[v231](2026-11-11-c010-results-discussion-draft-v231.md)。**首次暖单层W梯度与冷左形状S的投影严格负，S·W∈[−49.279302981289106,−49.2792637860736]，Htrue；混合Acc A·W严格正。** 这提供一个局部跨层成本机制，不再仅由有限端点差异推测冲突；没有新增参数步或动作质量结果。

## 冻结定义、控制与实际结果

W=原GT20_std002暖层loss_acc_rec的Gprivate梯度，未乘.8混合权重；其标量.37638741731643677。A仍为原.2cold+.8warm混合Acc，S仍为冷左同34帧max/RMS−GT比率。固定原E9/modelSHA/config/backend/grad-enabled caller、t.25、两根Y/Z/context/sem/target/clean及原全部9标量。A/S重算仅作旧SHA/norm/None精确控制，不重做两旧梯度本身的研究结论。

| 证书 | Float区间 | 符号 |
| --- | --- | --- |
| W·W | [481.30599854500366,481.30601457112067] | 严格正 |
| A·W | [412.154206397898,412.15422012661946] | 严格正 |
| S·W | [−49.279302981289106,−49.2792637860736] | 严格负 |

独立80Decimal均被Float界包含；74978237坐标同一Gprivate基，gamma上界1.664857324185869e−8。证书限表示FP32向量的真实内积，不是精确AD或真实网络实数导数误差界。新W norm21.9386874392718，SHA8ffcfa7d9280be9dae16e55d8d22c13aca99f0a28987bfa852c0301f045a4fca，None=[]。A norm18.927596483529328、SHA b0a139b75ab5cb9db02dbea25ddf7fc0ead6b5b017c17e9f17e515b4cd380491；S norm110.49280777003597、SHA5f7484f534d64a1484cb0a35904c3c81c8716c92350b6e5c5255348dcd3f026e，均与旧值精确一致。

S函数、完整原native_losses、certified_dot、TorchFK的AST均不变。实际S物理AA与targetAA SHA、原正S/唯一maxpair[1,33]/561pairs、跨度与ratio1e-8校准、SciPy/Torch1e-10 parity保持；旧单坐标AD/FD资格只作绑定元数据复用，不重跑FD，也不把旧单坐标资格当全局AD误差证明。W直接取暖层原Loss组件张量；3VJP中图保留至W，未把它误作混合A或.8W。

[新W及两控制元数据](../../logs/c010_shape_warm_acc_CPU_20261111_v1/readback/gradient_metadata.json)、[S·W](../../logs/c010_shape_warm_acc_CPU_20261111_v1/readback/dot_SHAPE_WARM_ACC.json)、[全部结果](../../logs/c010_shape_warm_acc_CPU_20261111_v1/readback/result.json)。

## 减少的不确定性与因果边界

在该基点表示梯度层面，沿−S使暖Acc一阶上升，沿−A使暖Acc一阶下降。这排除了“冷左S对暖Acc完全无直接不利局部符号、差异只能来自重新归一化”的解释。它支持固定组合成对暖Acc变差存在直接形状投影机制，但不证明该机制贡献了实际FP32有限差异的多少，也不排除归一化、舍入、有限非线性/路径等同时作用。

原λ=.017539706719236的组合仍可能相对基点降低暖Acc，因为A·W为正；S·W负不意味着组合的总投影为负，更不意味着目标空间一般不可行。原combo基点32UP42rawUP2cosDOWN、相对acc42UP12cosDOWN，以及全部旧收益退化/IAT/v5/闭候选保持。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNGflags UNKNOWN和旧STOP未知计数不回填。无联合质量、训练准入或默认推理改变。

## 全部代价与恢复

新180whole150worker15exitsoft120，实际whole12.687/worker9.656/独立退出1.203秒。源准备审查wall118.593秒含pin/noactive1.609秒，不重复相加；传输/preflight4.328秒另计。后续本机协调发布未全计时且非零，无本机科学计算。

四审查/40source28dependency8gate负fixture和2个数值零/None角色toy；1model/checkpoint、2native2full9、3GprivateVJP、3dot、SciPy2Torch2。0物理AD/FD、参数状态、候选、ODE、训练与持久更新。输入1,894,061,447B；19输出14,458B。RSSpeak/final3,451,195,392B，CUDA allocated1,109,333,504/reserved1,149,239,296B；worker family18,846,860,222/外部18,846,247,776B分列。原CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output4单1MiB/family32GiB/freeGPU10/RAM16/disk48GiB守门保持。

模型SHA仍47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5，所有参数/buffers/gradflags/空grad、WeightNorm cache/hooks/platform及Python/NumPy/CPU/CUDA RNG/flags恢复。typed恢复后一次发布/native双0/noalive19SHA，7664旧绑定保持。旧数据/权重/SHA/STOP/claim不改，无Git提交推送。[范围](../../logs/c010_shape_warm_acc_complete_JSON_20261111_v1/shape_warm_acc_coupling_scope.json)、[账本](../../logs/c010_shape_warm_acc_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_shape_warm_acc_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步

`SAVED_NORMALIZED_WARM_ACC_PENALTY_DECOMPOSITION_CERTIFICATE`：只用现存AA/SS/AS/AW/SW/WW、旧固定λ/r和成对暖Acc成本，认证理想归一化表示向量下的两个正代价：r·AW(1/||A||−1/||A+λS||)为归一化项，−r·λSW/||A+λS||为直接S项，二者和为相对−A的暖Acc一阶损失差。检验归一化项是否严格大于直接S项；若重叠保留未知。

Float80Decimal有向Gram/sqrt及exactFraction平方资格，5有理角色例；0模型/向量/候选，不再选λ或半径。理想实数表示向量代数不等于旧代码FP64组合逐坐标舍入或实际FP32位移，actual delta·W尚未测量；与已存有限差异的剩余差不能归因曲率。新CPU30whole24worker6exit/原小资源，当前未发预算未启动，无余额继承，旧两候选继续关闭。[完整唯一下一单元](../../logs/c010_shape_warm_acc_complete_JSON_20261111_v1/next_single_unit.json)。
