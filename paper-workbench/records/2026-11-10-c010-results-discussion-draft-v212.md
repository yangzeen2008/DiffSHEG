# C-010 结果与讨论 v212

2026-11-10；承接[v211](2026-11-10-c010-results-discussion-draft-v211.md)。**本轮在首项成对结果写出前因跨精度区间嵌套检查STOP，冻结“每项P更差向量均由方向变化主导”的科学假说仍UNKNOWN，不是科学否定。** 120个单状态向量分解已完整发布，可单独使用；失败worker不改、不重跑，所有旧质量退化保持。

## 原合同、已完成证据与缺失

`EXISTING_V210_ALL30_VECTOR_MSE_AMPLITUDE_DIRECTION_RESIDUAL_DECOMPOSITION_CERTIFICATE`。合法既有baseline/N/P/O四状态×30world-vector tuples，A=(a−b)²、D=2ab−2c、ε=savedMSE−(a²+b²−2c)，a/b为预测/GT RMS、c为cross mean dot。原306/30cos/单位/恒等式guard/反向控制均绑定保留，0模型/数组/新候选。

120tuple行全部完成Float向外与80Decimal定向包含核验；每个A/D/ε/原MSE/guard及闭合区间落盘，D在**全部120行严格正**，保存实数ε在原identity_roundoff_guard内。1个精确整数多项式身份A+D=a²+b²−2c及4个主导性truthfixture通过。只是保存读数代数资格，不是原FP32 kernel误差界或动作质量证据。

原计划要求P−N的方向增量>幅度增量绝对值+N/P原guard之和（两精度均成立）才称方向主导，另保留幅度主导/混合；但**paired_responses=0、opposite_control_responses=0**，paired_components.json/result.json均未发布。120tuple不允许补写30pair的未知或把H写false。

## STOP来源和适用范围

异常`IndependentFloat80DecimalContainment`发生在第一项paired.append序列的encdual调用。原错误/堆栈/worker及SHA原样保留。一个append含多个encdual参数，**实际失败的是哪一个参数和其数值区间未被记录，仍UNKNOWN**；不能假装捕获了具体余项或判为输入损坏。

源码存在可解释该类失败的验证规则问题：absup把各精度自身的保守上端点当成一个常数，再代入主导性margin。这样Float/Decimal分别评估的是带不同包络常数的保守表达式，并非同一个精确实数；一般不应再要求两表达式的区间互相包含。

精确整数反例（源码角色说明，不执行/恢复缺失pair数值）：共同真实∆A=1，Float包络[0,2]、Decimal包络[1,1]；共同∆D=3、guard=0。各自absupper为2与1，margin表达式为1与2。二者均是实际margin2的合法下界，但要求Decimal点2包含于Float点1会拒绝。**反例证明该通用验证要求不充分，不证明本次实际失败参数已定位。**

本轮减少了“单状态D是否只是数值容差允许的负项”及“已发布tuple是否合格”的不确定性：120均正、余项均在原guard内。对P/N变化的主导机制没有取得完整新结论。D=2ab−2c也是**幅度加权**的方向不一致项，即使其增量主导也不能等同于纯cos变化、神经机制或历史训练因果；自然度、协调仍未知。

## 全部成本、保护与退出

仅固定.158/原账户/指纹，初始probe无研究Python。4源码审查/23source变异/7依赖删除/8gate负fixture在激活前通过，但未覆盖“各精度自有包络点不应强制嵌套”这个角色反例；现已记录不足，不能用审查通过为失效检查背书。

新30whole15worker15exitsoft12forecast8，CPU1/RSS256MiB/input2MiB/output2MiB单1MiB/family32GiB/freeRAM16disk48GiB/prep180分计。实际whole **3.390秒**、worker **0.968秒**、退出回读 **1.265秒**；准备传输 **2.782秒**、初始probe **1.781秒**另列。本机工程协调发布未全计时非零；旧3小时余额不carry，失败预算已关闭，不以余量重跑。

实际120tuple/0pair/0control/1polynomial/4truth；0NumPy/Torch/model/checkpoint/数组/AD/FK/FD/solver/参数候选/新端点/ODE/训练/持久更新。输入hash 560098bytes；completion前输出300751、全部10输出304372bytes。RSS峰/最终26030080/26030080bytes，worker/external family峰18847131252/18846534100bytes分列，两次family检查。

finally PythonRNG未变、无数值库、末次资源PASS。worker/launcher原生**双1**，无强杀、noalive、10输出SHA回读，错误stderr完整保存；不能把正常收束误称成功科学运行。6379继承绑定、旧数据/权重/SHA/STOP/claim/未知计数原样保留，默认推理未改、无Git提交推送/其它服务器操作。旧v210固定探针、旧G/v203/v205关闭、I/AT及v5、原neural/v194/v188最终RNGflags未知均不改。

## 唯一下一步：独立的误差水平问题

`EXISTING_CERTIFIED120_VECTOR_ERROR_LEVEL_DIRECTION_SHARE_OR_CLOSE`。不修订并重跑失败30pair单元；只用**已经发布的120单状态证书**提出新的水平假说：每行D/(A+D)是否都>1/2。它问的是单点误差**水平**中方向项的占比，不能补回P−N**变化**主导性的未知。若不成立完整保留异质行，不将占比解释为解剖/神经/训练主因。

核验来源、A非负/D正/分母正，分别对同一精确ratio作Float和80Decimal保守界；原ε/guard、全部306/cos与质量退化不丢。区分同一精确量与各lane自有包络表达式，不错误强制后者互相嵌套；激活前补精确有理角色反例与符号fixture。0新tuple、缺失pair重构、model/数组/AD/FK/FD/候选/训练。4审查/完整闭包负fixture后一次新CPU30whole15worker15exitsoft12forecast8/CPU1RSS256MiBinput2output2单1MiB/family32/freeRAM16disk48/prep180分计，原固定pin/STOP/claim、失败不重试。**本轮不启动下一工作、不发新预算，失败单元保持关闭。**

证据：[原STOP与实际计数](../../logs/c010_vector_components_JSON_CPU_20261110_v1/readback/completion.json)、[120单状态证书](../../logs/c010_vector_components_JSON_CPU_20261110_v1/readback/tuple_components.json)、[源码失败分析](../../logs/c010_vector_components_JSON_STOP_complete_20261110_v1/source_failure_analysis.json)、[完整成本](../../logs/c010_vector_components_JSON_STOP_complete_20261110_v1/all_cost_time_and_calls.json)、[范围](../../logs/c010_vector_components_JSON_STOP_complete_20261110_v1/STOP_closed_scope.json)、[下一单元](../../logs/c010_vector_components_JSON_STOP_complete_20261110_v1/next_single_unit.json)、[收束入口](../../logs/c010_vector_components_JSON_STOP_complete_20261110_v1/final_state.json)。
