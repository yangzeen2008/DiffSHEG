# C-010 结果与讨论 v183

2026-11-10；承接[v182](2026-11-10-c010-results-discussion-draft-v182.md)。**新pose感知完整29项单元在AD前因原始跨度代表图与原误差成本基点值的错误全等检查STOP。** 没有测出新列、求解或质量结果。独立来源/手工符号核验说明：合格OVER分支内，跨度与跨度误差梯度相同而值不同。新worker封闭、不修复重跑；这不是pose感知假说的负结果。

## 原冻结实验与实际执行

依据v181实测pose25负耦合及v182投影后两幅度max仍可保守下降的新直接证据，完整实现了新函数/唯一MappingProxy上下文、29精确来源、矩阵补齐和一次原L2 SLSQP提议通路。29项明确拆为7个basis目标、10个profile和12个omitted目标，能量字段按各来源类型映射；没有遍历非目标已知coverage记录。

旧232单元按原值保留；互易、自能量、v181pose—anchor与v175max对互积可复用21个新列单元，因此只冻结21G VJP/37个缺失dot/21即时journal/2CPU bank，补齐58个新列单元。随后原29 key/baseline/guard/quarter和原请求参数L2 cap不变，Gram10双精度SPD、一次SLSQP最多200迭代、原58线性门与100项范数资格，未准入参数向量、FP32 finite或训练。

4源与4审查hash PASS、8个失败/缺审查负fixture和legacy重绑namespace stub均在连接/激活前通过。准备阶段出现过一次Windows CRLF源匹配失败和一次修正命令的shell引号失败，均未连接或启动模型；初始freeze源码及事件保留，现存控制/private文件只以byte相同方式接续。完成冻结后只激活一次，不隐去这些准备成本或称它们为科学重试。

实际完成同一输入/噪声/t=.25的冷暖两root、2次完整九项基点前向、4 SciPy FK/4 Torch FK，以及原12物理FD资格复用和29源字段前置资格；新全等检查在任何AD前停止。**AD、新dot、gradient journal、290矩阵、Gram10资格、SLSQP提议、参数候选和finite质量均为0。** 不从可执行代码或CPU/门禁成功推质量证据。

## 新减少的不确定性：成本值与梯度代表值的区别

已有同一点冷左腕all34 pair_max记录为raw **5.592016091185311 cm**、GT **5.543877202763058 cm**、absolute_error **0.04813888842225289 cm**；旧coverage明确资格为OVER、abs分支已分辨、max活动对唯一。原29中`basis/amplitude`的f0就是该absolute_error，原guard/quarter仍为1.4813888842225291e−5和.012034722105563223。

native `cold_span(pp)`返回`dist.max()`，`finite_graph['amp']`保存该原始跨度；它是旧梯度basis的可微代表。记s(θ)为raw跨度、T为固定GT跨度、f(θ)=|s(θ)−T|。在当前合格OVER邻域，

f(θ)=s(θ)−T，∇G f=∇G s；T非零时f与s的值不相等。

所以“梯度代表图数值必须等于原成本基点值”不是普遍正确的来源检查。这里不能改f0成raw跨度，也不应把梯度符号反过来修补：OVER分支正号保留，GT常数平移解释值差。基点值、原成本guard/quarter和可微梯度代表各有角色。相同理由不允许从局部梯度相同推有限更新后分支仍安全。

worker的通用STOP文本未携带具体失败row；上述amplitude差异是按源码绑定顺序和已发布标量证明的**充分触发原因**，不是新增逐row运行日志。mixed_full9基点218.2049102783203与首个旧f0精确相等；其它28项未在此审查中发现新差异，不代表本轮重新认证了全部图。独立29项来源角色表单独保存，没有新增数值kernel。

这排除了“此次STOP说明新pose感知空间不可行”或“raw/span成本梯度必然不同”的解释。旧232响应、原八基L1/真实L2闭域、固定九维证书失败以及v182局部pose中性界均未被推翻。完整29×10矩阵、其局部见证、有限动作幅度/姿态/表情/自然度/协调仍UNKNOWN。

## 全部代价、退出与未知

仅原固定192.168.50.158/Administrator/主机fingerprint，独立180秒whole、150worker、15退出读回，CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output4MiB_single1MiB/family32GiB/startGPU10RAM16disk48/准备180秒分计不扩大。whole退出读回 **9.000秒**、worker **6.172秒**、独立退出读回 **1.188秒**、准备 **4.594秒**。协调、源码staging失败修正、实现/审查/符号分析/发布未完整计时，非零。

输入哈希1900068147 bytes、worker已采样RSS峰2159284224 bytes、completion前输出63195 bytes、全部读回69244 bytes；外部watchdog family峰18847834817 bytes独立保存。worker最终family/CUDA allocated/reserved峰没有结果字段发布，**UNKNOWN，外部family不代填**。

native worker/launcher双1、无强停、无存活进程，独立逐输出SHA回读完成。当前Python/NumPy/CPU/CUDA RNG、flags、platform cache恢复均true，模型前后SHA均47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5；无参数干预。末次全部parameter/buffer/requires_grad/empty.grad联合门未到达，**UNKNOWN，不以SHA相同代替gradflags证书**。原neural最终RNG/flags及其它历史未知不回填。

4660条旧绑定原样保留、不重读封存payload；I/AT负结果与讨论v5、旧全306成本166改善/15退化/3非零未分辨/122不变及16raw增加、旧六基负结果、warmacc一阶/有限反转、全部数据/权重/SHA/STOP/claim/未知计数保持。不改默认推理、不提交推送Git、不操作其它服务器。新预算已收束，不转下一批。

## 唯一下一步

`RAW_SPAN_AFFINE_COST_BRANCH_TRUST_ORIGINAL_L2_CAP_INFORMATION_JSON_UNIT_OR_CLOSE`：转向独立的分支信任信息分析，检验“原请求G参数L2 cap本身足以使冷raw span的一阶预测留在OVER侧”这一可证伪命题。仅用已发布e0、G范数、原cap和原quarter门，在LAN做Float/80Decimal的cap·norm/e与线性分支margin界；若cap·norm下界>e0上界，可用符号δ=−cap·g/‖g‖否证cap-only的一阶分支保证，不能推实际有限跨GT。另验证原每成本正guard与quarter线性下降走廊e0−d∈[.75e0,e0−guard]的正性，区分完整约束与单一norm球。Jacobian变化、曲率、FP32和max活动切换仍未知。

这不是修复重跑本worker，也不准入新的模型/AD/参数候选或训练；另冻一个30/15纯JSON单元全部代价/资源/STOP/退出条件后才可执行。本轮无活跃worker、准备队列或后续预算。

证据：[原生STOP](../../logs/c010_pose_aware_full29_CPU_20261110_v1/readback/completion.json)、[精确29源资格](../../logs/c010_pose_aware_full29_CPU_20261110_v1/readback/full29_source_qualification.json)、[源/常数平移角色核验](../../logs/c010_pose_aware_full29_stop_cost_alias_complete_JSON_20261110_v1/cost_value_gradient_alias_review.json)、[冻结合同](../../logs/c010_pose_aware_full29_CPU_20261110_v1/complete_contract_receipt.json)、[状态恢复](../../logs/c010_pose_aware_full29_CPU_20261110_v1/readback/state_restoration.json)、[退出SHA](../../logs/c010_pose_aware_full29_CPU_20261110_v1/independent_exit_SHA.json)、[全部代价](../../logs/c010_pose_aware_full29_stop_cost_alias_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_pose_aware_full29_stop_cost_alias_complete_JSON_20261110_v1/final_state.json)。
