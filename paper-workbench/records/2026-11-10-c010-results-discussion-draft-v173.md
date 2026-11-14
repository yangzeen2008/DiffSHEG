# C-010 结果与讨论 v173

2026-11-10；承接[v172](2026-11-10-c010-results-discussion-draft-v172.md)。**本轮八基外残差数值单元STOP，未发布result；四项派生残差、聚合界、全G证书扩展与允许残差半径均保持UNKNOWN。** 原worker/合同/SHA/STOP/claim保留，不修复重跑，不读取或追认未发布临时值。随后完成了独立的手工符号交叉信息审查，未执行第二次数值研究。

## 明确的源码失败原因

原worker第7行R为exclusive preparation目录Path；第159行又把R绑定为聚合残差范数区间list。第165行最终check在写result前调用资源守门，check读取全局str(R)作为目录，触发`Named family available`。这是可避免的变量所有权错误，不能解释为科学负结果或动作退化。

预检全部命名family/输入SHA/主机门通过；错误栈、两次R赋值AST及原SHA相互对应。原生worker/launcher均exit1，无强停；独立noalive与逐文件SHA读回完成。末次check之前的源码到达性不能代替数值结果或最终专用遥测。所有临时数值和未构造的专用计数不回填，也不以修正别名后的再次执行替代原STOP。

本轮已经冻结的数值假说——旧范数/投影能否扩展固定证书到全G私有空间——仍UNKNOWN。不能宣称聚合残差非零、四目标八基外界已通过或全G被排除。v172原固定八基、29原guard/quarter/原真实L2预算的上界.856756293932闭域证据原样保持。

## 完成的独立符号分析

[残差信息手工审查](2026-11-10-c010-residual-information-audit-v173.md)给出与丢失数值无关的恒等式。令S为八基子空间、g_i=p_i+r_i且r_i⊥S，四个非基目标的固定证书系数为c_i，则

\[
\|\sum_i c_i r_i\|^2=\sum_i c_i^2\|r_i\|^2+2\sum_{i<j}c_ic_j\langle r_i,r_jangle.
\]

四个单体范数和八基投影不自动给出六个交叉项。条件性的符号补全反例：两个非零残差沿同一正交补轴同向/反向，保留各自范数和旧投影，却改变聚合能量。这不代入实际E9值，不构造另一真实模型；它仅禁止未经证据假定独立、正交、同向或抵消。

当前29×8矩阵的列是旧八基方向，不直接测这四个非基梯度之间的六个互积。若引入旧FP32有限探针，应另核验其扩展span/Gram；不能把同例±探针标签当作残差互积。本轮没有核验这些额外Gram，也不填它们的缺值。

新的六个实际目标互积可结合已有投影项，直接决定四梯度组合的交叉能量；这给出下一数据单元的明确用途，不声称数值已经取得或一定支持新基改善。

## 质量、范围与全部代价

0模型/AD/数组解码/新物理测量、0参数方向或候选/finite/训练。本轮手工审查是0数值核的局部代数和源码分析，不是动作质量证据。旧v163候选166改善/15明确退化/3非零未分辨/122不变及16逐值增加、旧六基负结果、v165 warm左free加速度向量残差负一阶/正有限反转与14一阶遗漏、原17见证/七基域关闭、I/AT负结果v5、全部旧数据/权重/SHA/STOP/claim/未知保持。自然度、协调、原neural最终RNG/flags仍未知。

仅已授权192.168.50.158固定身份/fingerprint；原CPU4/RSS16/CUDA10/11及IO资源上限保持，本轮更紧CPU1/RSS256MiB/input4MiB/output总单1MiB/family32GiB/freeRAM16GiB/disk48GiB。独立新30秒whole/15worker/15退出读回、准备180秒单计；预算已收束，余额不作下一预算。

whole退出读回 **4.812秒**，worker完成STOP记录 **2.234秒**，准备连接/传输/源输入SHA/资源元数据 **2.579秒**，本地触发至静态切点协调 **487.864928秒**；之后调用/发布、STOP后手工审查的协调时间未完整计时，非零。

completion实际报告input JSON 787068 bytes、RSS峰值 24977408；外部watchdog family峰值18846513042 bytes。worker自己的最终family峰值与专用计数未发布，记UNKNOWN，不能用外部不同口径替代。worker写completion前输出计数233 bytes，完整读回含stderr为7078 bytes。遥测数组解码/模型/AD/更新/原Q/新物理测量均0，源码可以推导的256投影项等计划上界不冒充最终实际计数。

当前Python RNG未变、数值数组模块未载入，未接触neural参数/RNG；原neural最终状态未知不回填。原生双exit1/noalive/输出SHA完整保留；源码诊断与本地发布核验不是科学重算，也不恢复临时变量。

## 唯一下一步

`ACTUAL4_GRAM6_CROSSDOT_FULL_G_CERTIFICATE_CONDITIONAL_DERIVED9_COMPLETE29_UNIT_OR_CLOSE`：新的直接数据假说，不重跑本次失败三角界。固定四个证书非基目标，先4次G VJP/六个新目标互积，原norm/energy/None/geometry/基点控制与逐目标即时journal。完整active梯度Gram优先核验同一证书能否关闭全G私有空间；若能，跳过新基阶段。只有新数据资格聚合方向在八基外为正且原证书不能关闭全G，才在**同一有界单元**条件式使用固定证书导出的一个第九基：原232响应精确保持，最多再17次G VJP/68新dot补齐完整29新列，9Gram和原真实L2局部门双区间资格，一次19变量SLSQP只提议、不合格UNKNOWN。总上限21G VJP/74新dot/21目标journal，0参数方向候选/FP32finite/训练，不任意再扩基。

路径所有权守门须从__file__重新取得或通过不可重绑定的唯一AST赋值名使用，科学区间不得复用owner标识；此要求适用于新单元，不激活本次修复版。完整新独立时间、原资源、样本/步数、所有质量代价、停止恢复native退出noaliveSHA合同须在激活前冻结；当前无活跃worker/准备队列/新预算。旧受限八基闭域、所有有限质量退化和历史未知/本次STOP均保持。

证据：[原STOP completion](../../logs/c010_aggregate_outside8_CPU_20261110_v1/readback/completion.json)、[独立退出SHA](../../logs/c010_aggregate_outside8_CPU_20261110_v1/independent_exit_SHA.json)、[源码因果诊断](../../logs/c010_aggregate_outside8_CPU_20261110_v1/source_failure_diagnosis.json)、[手工符号审查](2026-11-10-c010-residual-information-audit-v173.md)、[全部代价](../../logs/c010_aggregate_outside8_stop_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_aggregate_outside8_stop_complete_JSON_20261110_v1/final_state.json)。
