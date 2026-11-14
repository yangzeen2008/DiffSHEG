# C-010 结果与讨论 v177

2026-11-10；承接[v176](2026-11-10-c010-results-discussion-draft-v176.md)。**来源确定的正交第九基完整29项单元在新梯度回传前STOP；2个原基点前向完成，新增AD/互积/梯度journal/SLSQP/固定弱对偶均0。** 原worker/合同/SHA/STOP/claim保留，不修复重跑。完整29新列、新9维局部见证或关闭仍UNKNOWN。

## 原因与实际执行边界

本次已冻原E9/dev0/t=.25/cold及warm34点，20G VJP/19dot/20journal/单原梯度bank，来源由v176非零残差证据确定的数学b9，旧232保持、一次19变量SLSQP和固定v172权重双区间核验、0参数位移/候选finite。独立180秒whole/150worker/30退出读回及原资源上限在激活前固定。

worker第775行构建期望梯度metadata时遍历全部12条coverage行，统一读取`gradient_energy_accumulated`。其中cold左手all34 RMS和max是已知基来源记录，只含gradient_norm，不含这项新行累积能量字段。它们的原始key甚至不属于本次29项key列表（对应基目标已有独立basis标签）。因此是**不必要的未过滤行触发异构schema错误**，不是所需19项真实输入缺失，更不是动作负结果。所选anchor及19项中span来源行的该字段均存在，但此次不据此修复或重跑旧worker。

本次静态AST/原生图段身份检查未能捕捉记录类型错误，不能当成schema运行资格或科学质量证据。两个基点的baseline/regularity/旧几何对照已通过，原orthogonal_basis_definition标量包先写出；它仍是部分定义包，**不是完整29响应、提议或最终科学result**。没有从失败临时变量恢复数据，也不把源到达性当实际AD计数。

## 完成的独立固定证书依赖审查

冻结v172的58个非负质量权重不变、原29 guard/quarter/请求真实L2不变。对精确正交基，Gram9=blockdiag(C8,1)，因此弱对偶支持二次式为q9=q8+a9²，第九坐标为

\[
a_9=\sum_i\mathrm{cap}\left(y_i^L/\mathrm{guard}_i-y_i^U/(0.25f_i)ight)R_{i9}.
\]

非零权重只有8行：其中3个旧basis lower和1个anchor RMS upper属于原八基，第九响应按投影定义精确为0；两项warm幅度max的响应由v176新残差能量/交叉已知。**仅两个非零权重行仍未知：warm右腕free world derivative2和cold pose25。** 原19个待测目标中的其余17个权重对这份固定证书为0，故不必为这份证书先测它们的rawdot。

这不表示17项原始质量约束无关：它们仍全部保留在29项原域中；非负加权和可把它们的权重置0形成必要条件，但不能从可行见证删掉。原20AD/19dot完整提议单元不重试，新的问题只关注固定证书的两处缺失响应。

若实际beta>0，固定证书margin上界为(b+√(q8+a9²))/beta。要小于1，需a9落入由√((beta−b)²−q8)确定的窗口（根号内正且全部有向区间资格时）。本轮只给出恒等式与来源支持分类，**没有计算窗口数值、其存在性或当前a9**。这些均保持UNKNOWN；不以solver/KKT或符号形式代替数值证书。

## 证据范围、退化与代价

v176两残差能量正、残差互积[19683.84288,19683.88724]和相关约.4465保持，原八基L1/真实L2闭域保持。没有新增全G或新9域可行/关闭证据。旧v163的166改善/15明确退化/3非零未分辨/122不变及16逐值增加、旧六基负结果、warm左free加速度向量残差负一阶/正有限反转、遗漏一阶代价、I/AT负结果与讨论v5、全部旧数据/权重/SHA/STOP/claim/未知计数保留。自然度、协调、原neural最终RNG/flags未知保持。

仅固定192.168.50.158主机/account/fingerprint，独立新180/150/30与准备180秒单计，CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output总4MiB单1MiB/family32GiB/startGPU10GiB/RAM16GiB/disk48GiB不扩大。实际1模型/1 checkpoint、4 feature数组+7 label数组、2新随机张量、2 native前向/2完整9项loss、4 canonical FK/4 Torch FK；0新增AD/dot/journal/优化器/更新/原Q/新FD/新finite质量。

whole退出读回 **9.360秒**，worker STOP **6.187秒**；准备连接/传输/源SHA/资源元数据 **4.265秒**，分开记录。实现、协调、静态检查、schema诊断、符号审查与发布未完整计时，非零。新预算已收束，余额不转下一批。

completion报告input hashed 1899123166 bytes、RSS峰值2157801472 bytes，写completion前输出50569 bytes，全部读回54646 bytes。外部watchdog family峰值18845339020 bytes。worker最终family和CUDA allocated/reserved峰值未随result发布，保持UNKNOWN，不由计划上限或其它口径回填。

当前Python/NumPy/CPU/CUDA RNG、flags与platform cache恢复通过；状态回读wholemodel前后SHA相同且无参数干预。**末次全参数/缓冲区/requiresgrad/空.grad专门守门未到达，整体该门保持UNKNOWN_UNREACHED**，不把SHA相等偷换成所有gradflag检查。原neural最终未知不回填。native双exit1、无强停、独立noalive和逐文件SHA读回通过；4391条继承绑定原样保留，不重哈希封存payload。不改默认推理、不提交推送Git、不操作其它服务器。

## 唯一下一步

`ORTHOGONAL9_FIXED_DUAL_TWO_MOMENT_WINDOW_CONDITIONAL_MEASURE_UNIT_OR_CLOSE`：一个新的固定证书决策单元，先以原58权重/原29质量门/原预算、新残差9几何，在LAN做Float/80位Decimal闭域窗口与仅两未知单位基响应的保守范数界审查。若已能判定这份固定证书不可能关闭，则无AD结束、可行性仍UNKNOWN；若所有允许响应已足够关闭，则直接资格新受限9域。只有两个缺失响应确实能改变该决策且窗口资格通过时，**同一完整有界单元**追加g_allmax重建+两个指定遗漏目标，共最多3G VJP/2dot/3即时journal，求新两响应并完成固定9维弱对偶核验。

双upper<1只能关闭新受限9域，否则UNKNOWN，不称可行。0 SLSQP/权重搜索/KKT/新基/参数方向候选/finite训练。对准确三个来源记录预先验证每个必需字段，不能再假设all12同schema；整个JSON+条件native单元准备到可执行并另冻独立时间/原资源/完整质量代价/STOP恢复退出SHA后才激活。当前无活跃worker、准备队列或新预算；v173/v174/v177失败worker均不修复重跑。

证据：[原STOP](../../logs/c010_orthogonal9_gate29_CPU_20261110_v1/readback/completion.json)、[schema与固定权重依赖审查](../../logs/c010_orthogonal9_gate29_CPU_20261110_v1/source_failure_and_dual_dependency_audit.json)、[部分定义包](../../logs/c010_orthogonal9_gate29_CPU_20261110_v1/readback/orthogonal_basis_definition.json)、[状态恢复](../../logs/c010_orthogonal9_gate29_CPU_20261110_v1/readback/state_restoration.json)、[独立退出SHA](../../logs/c010_orthogonal9_gate29_CPU_20261110_v1/independent_exit_SHA.json)、[全部代价](../../logs/c010_orthogonal9_stop_dual_scope_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_orthogonal9_stop_dual_scope_complete_JSON_20261110_v1/final_state.json)。
