# C-010 结果与讨论 v184

2026-11-10；承接[v183](2026-11-10-c010-results-discussion-draft-v183.md)。**原请求参数L2 cap本身不能保证冷左腕raw跨度的一阶预测留在OVER侧；原逐成本quarter约束却给出严格正的一阶余量走廊。** 两者不是同一种保证，不能以norm小替代成本/分支检查。LAN纯JSON完成，不重启v183worker，没有实测有限跨GT或新动作质量。

## 可证伪问题与来源

沿用同一模型SHA/基点baseline/regularity、原29成本字段与原请求参数L2 cap **.00268994828650333**。当前冷左腕max raw **5.592016091185311 cm**、GT **5.543877202763058 cm**、误差e **.04813888842225289 cm**，旧OVER/abs/max唯一活动分支资格保持。实际raw-span G梯度norm **296.44969610004114**、energy **87882.42231780673**，与旧8 Gram来源精确绑定；原误差guard **1.4813888842225291e−5**、quarter **.012034722105563223**不变。

v183已证明局部f=|s−T|=s−T和∇G f=∇G s，值不能普遍相等。本轮只检验更弱且明确的假说：“原norm cap单独保证线性预测s_linear−T>0”。cap未假定为任何非线性Lipschitz或曲率控制。

## 有向区间与反例

| 量 | Float保守区间（独立80位Decimal同结论） |
|---|---|
| cap·‖∇G s‖，cm | [0.7974343440841258, 0.7974343600333513] |
| cap·norm/e | [16.565280232066385, 16.565287514493793] |
| 线性分支阈值半径e/norm | [0.00016238464223151947, 0.00016238471361904513] |
| norm球最坏线性有符号余量e−cap·norm，cm | [-0.7492954817110986, -0.7492954455618728] |
| 原quarter/guard线性余量走廊，cm | [0.03610415874168965, 0.04812408463341068] |

最坏余量双upper均小于−1.01e−8，故cap-only假说被否证。符号取δ=−cap·g/‖g‖，其norm等于原cap、线性有符号余量e−cap·‖g‖<0，给出不依赖角度未知的线性球反例。没有构造该参数向量，也**没有声称它满足其余29项约束**。阈值半径仅为当前Jacobian线性化的阈值，不能当成实际网络安全半径，更不据此缩小原cap。

令d为同一点原误差成本的一阶下降量。原门要求guard<d<e/4，则s_linear−T=e−d∈(3e/4,e−guard)。保守走廊下界.03610415874168965 cm、上界.04812408463341068 cm，非空且严格正，两精度通过。原请求norm球包含的方向多于全部逐成本门通过的方向；球的反例不推翻quarter约束，也不判完整29项可行/不可行。

## 有限质量的适用边界

若某quarter合格方向的实际raw-span非线性余项满足|s_actual−(s0+〈g,δ〉)|<3e/4，才可据此保留OVER侧；本轮没有测得这个余项界。Jacobian变化、曲率、FP32舍入和max活动对切换仍UNKNOWN。已知warmacc一阶下降/有限反转保持，不能从这里的一阶正走廊宣称有限改善。

“仍在OVER侧”也不同于“误差下降超过原guard”：后者还要求有符号非线性余项<d−guard。原允许d可任意接近guard，因此仅靠原guard/quarter不存在对**已分辨收益**统一严格正的余项容忍量。正分支余量不能代替收益余量。这是分析边界，不是新的曲率或动作测量。

本轮减少了norm cap是否足够、quarter门是否仍有独立作用的不确定性，为继续原成本语义与完整门检验提供依据；没有识别历史训练/FM抖动主因，也没有获得姿态、幅度、表情、自然度或协调的有限质量改善。

## 全部代价与来源通路

仅固定授权192.168.50.158/account/fingerprint。独立新30秒whole/15worker/15退出读回、CPU1/RSS256MiB/input4MiB/output总单1MiB/family32GiB/freeRAM16GiB/disk48GiB/准备180秒分计，无CUDA。3项审查与全部源SHA PASS、6个无进程负fixture均在连接激活前通过。

未激活的本机v1准备曾因旧Torch prediction raw **5.5920160911853145** 与SciPy world source raw **5.592016091185311**逐位比较失败；两者已在旧资格记录原parity guard 5.602016091185315e−8内。该问题在连接前由元数据检查捕获，v1全部冻结源码/合同/SHA保留，0连接/进程/模型/AD。v2改为精确绑定`metric.source_value==published world`及旧OVER分支，并保留原Torch/SciPy资格，没有放宽原门或科学重试。这也要求后继明确记录计算通路，不能给不同合法计算通路添加无依据的逐位等式。

唯一新增载荷传输是一份已发布、非封存alias审查JSON，**19722 bytes**、SHA d5df110d88ada350ec0aad78496e305523bb52de7507232a72f78953c0076131，复制到独占prep并远端SHA回读，其余JSON已在LAN。准备 **2.156秒**包含连接/传输/输入与资源元数据；whole退出读回 **3.531秒**、worker **1.140秒**分计。协调/实现/未激活准备审查与发布未完整计时，非零。

输入JSON 859853 bytes，RSS峰24129536 bytes，worker family峰18848791998 bytes、外部watchdog峰18848735544 bytes分别保存；completion前输出6874 bytes，全部读回7583 bytes。Python RNG未变、数值数组模块未导入，native worker/launcher双0、无强停、独立noalive/全部输出SHA通过。1个cap-only球case和1个原quarter条件case、双精度，0模型/AD/FK/新dot/数组/Gram/逆解/SLSQP/新基/参数方向/候选/finite/更新/原Q/训练。

4717条继承绑定原样保留、不重哈希封存payload。原29 guard/quarter/cap、旧232、旧8 L1/真实L2闭域、固定9证书失败、v182局部pose中性界、v183 STOP/末次allgradflags与worker CUDA/family未知、I/AT负结果和讨论v5、旧306成本166改善/15退化/3非零未分辨/122不变及16raw增加、warmacc有限反转，以及全部数据权重SHASTOPclaim未知计数保持。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN_PRESERVED。预算收束，不改默认推理、Git或其它服务器。

## 唯一下一步

`TYPED_ORIGINAL_COST29_GRAPH_TWO_COLUMNS_COMPLETE_L2_WITNESS_NATIVE_UNIT_OR_CLOSE`：以v183的常数平移、当前计算通路核验和本轮cap-only反例为直接依据，构造**原成本语义显式类型化**的新29图单元：amplitude cost明确为|raw−GT|，raw代表只用于basis关系，OVER同梯度而非同值；28其它cost、原逐成本guard/quarter及原L2 cap保持。各项源值使用对应通路及原算术parity门，不能以成本resolution guard掩盖错误。

一次完成29 actual-cost图→同点21G VJP/37缺失dot/21即时journal/2bank→290响应与Gram10 SPD→一次SLSQP最多200→29原门和100范数项双精度资格；只全通过称局部见证，其余UNKNOWN。原232单元与缓存21个新列值不变，不缩cap、不扫剂量、不构造参数候选或finite/训练。新代码从已准入graph setup以新唯一私有typed上下文实现，先通过全部29值/affine角色/source-lane元数据fixture、4审查hash硬门禁/负fixture与新独立<=180秒原资源合同，整个通路可执行后再激活；末次参数/buffer/requires_grad/empty.grad检查移入可用快照下的共同finally，STOP也明确记录资格或UNKNOWN。

这是新的原成本语义控制实现；v183 worker、SHA、STOP和未知不修改重启，本轮没有发后继预算或准备队列。

证据：[LAN解析](../../logs/c010_span_branch_trust_CPU_20261110_v2/readback/result.json)、[冻结合同](../../logs/c010_span_branch_trust_CPU_20261110_v2/complete_contract_receipt.json)、[连接前来源通路审查](../../logs/c010_span_branch_trust_CPU_20261110_v2/pre_activation_source_lane_review.json)、[准备与传输](../../logs/c010_span_branch_trust_CPU_20261110_v2/preparation_transfer.json)、[退出SHA](../../logs/c010_span_branch_trust_CPU_20261110_v2/independent_exit_SHA.json)、[全部代价](../../logs/c010_span_branch_trust_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_span_branch_trust_complete_JSON_20261110_v1/final_state.json)。
