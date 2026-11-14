# C-010 结果与讨论 v181

2026-11-10；承接[v180](2026-11-10-c010-results-discussion-draft-v180.md)。**实际pose25对幅度残差基b9的梯度响应明确为负：沿原本可降低两项幅度max的负b9方向，pose25的一阶成本上升。** 测量也已足够证明旧固定v172权重证书不能关闭该九维域，因此按冻结规则未追加D2。实际完成2G VJP/1dot/2即时journal，0参数位移或有限候选，不称动作质量改善或九维可行/不可行。

## 新实测因果关系

同E9/dev0/t=.25/cold及warm34点、原262个G-private参数/74978237坐标、原29 guard/quarter/请求L2与58固定权重。新来源记录只在函数内加载并经精确三个记录字段、baseline/regularity/model SHA/norm/energy/None/geometry控制；旧232响应和资格8投影保持。

重建warm左all34 max梯度g_a以及cold pose25梯度g_p，L2范数分别265.6980338954312和.5631005179216034，与旧记录精确一致。新raw内积为 **−7.277632062165045**，padding7.287632062165044e−8。减去已资格八基投影交叉并除以r_a=(I−Proj8)g_a的正范数，得到：

\[
\langle g_p,b_9angle\in[-0.041778716544677026,-0.041778667626995586],\quad b_9=r_a/\|r_a\|.
\]

独立80位有向Decimal同为负，sign guard1.01e−8。因负b9方向的一阶成本变化是−⟨g_p,b9⟩，它**增加pose25局部成本**；先前已测r_a与另一warm max残差正耦合，故这里揭示的是“两个幅度max可共同下降，但另一个姿态成本反向”的实际G梯度取舍。旧八基方向对b9的一阶值仍按投影定义为0。

这是当前实现梯度的局部因果响应，不是已执行有限动作的pose退化，不归因历史Adam、训练过程或全部段内抖动。它也不声称G参数可只改变一个关节或端点。

## pose-first判定与D2跳过

pose25加权贡献m_P=c_P R_P9的Float区间为 **[−10.451901378009019,−10.4518891401323]**。它在v180未拒绝走廊[−60.487965016231186,−56.63082525329569]之外。仍让D2在本次资格残差范数界内变化，得到：

- a9区间[46.64693317351518,49.568066577870376]。
- 固定证书margin区间 **[46.37450612884957,49.26678276363926]**；Decimal为[46.37450612885209…,49.26678276363672…]，双下界均大于1+guard。

因此这份**固定权重**证书不可能给出关闭上界，D2不能改变该判断，按预注册提前结束，没有测D2的新rawdot。新受限九维域本身的可行/不可行仍UNKNOWN，其它权重能否形成证书也未知，不能把“证书不能关闭”反转为可行见证。原八基L1/真实L2域依旧关闭。

## 本次原生技术准入实际完成

所有新来源/control状态在函数内部，唯一模块入口C010_POSE_FIRST_CONTEXT只绑定一次并返回只读MappingProxy；新科学函数无global声明，原native段无该名称写入。旧原生段即使仍将selected设为set，也不影响私有上下文。精确三个来源记录在模型前逐字段资格，未遍历旧异构coverage能量字段。

四份指定审查（含native_readiness）都绑定worker/plan/controller/gate SHA，且PASS状态在任何连接/激活前硬校验。八种metadata负fixture包括native readiness FAIL/缺失，均不能继续；重现旧selected set重绑定的命名空间fixture读取新上下文仍正确，试图改写私有外层mapping被拒绝。这些fixture没有启动模型/原生进程或执行研究数值核。

本次实际原生调用完成、末次全参数/缓冲区/requiresgrad/空.grad守门通过，当前Python/NumPy/CPU/CUDA RNG、flags及platform cache恢复通过。准入只针对这些SHA绑定的新单元；旧v173/v174/v177/v178源码、SHA、STOP及未到达守门的历史UNKNOWN不回填、不修改重跑。

## 全部质量与代价

1模型/1 checkpoint、4 feature数组+7 label数组、2新随机张量，2 native基点前向/2完整九项loss、4 canonical FK/4 Torch FK；2G VJP、1新rawdot、2即时梯度journal、1pose筛选/1最终固定证书判定、1bank，0条件D2 VJP/新物理AD/新FD/原Q/优化器/更新/新基/SLSQP/KKT/权重搜索/参数方向或候选/FP32finite/训练。原29质量门和58权重全部保持。

仅192.168.50.158固定主机/account/fingerprint，独立新180秒whole/150worker/30退出读回、准备180秒单计，原CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output总4MiB单1MiB/family32GiB/startGPU10GiB/RAM16GiB/disk48GiB不扩大。

whole退出读回 **13.110秒**，worker完成 **10.047秒**，result静态切点9.609秒；准备连接/传输/源SHA/资源元数据 **4.406秒**，分别记录。实现、协调、namespace/gate fixtures、审查和发布未完整计时，非零；新预算已收束，余额不转下一批。

input hashed 3777345356 bytes；RSS峰值2850729984 bytes，CUDA allocated/reserved峰值1105016320/1126170624 bytes。worker family峰值18846577808 bytes、外部watchdog 18845990357 bytes分别记录；写completion前输出87744 bytes，全部读回90817 bytes。模型前后SHA均47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5，无参数干预；native双0无强停、独立noalive及逐文件SHA读回完成。

旧全306的166改善/15退化/3非零未分辨/122不变及16raw增加、六基负结果、warmfree加速度向量残差一阶/有限反转、遗漏成本、I/AT负结果与讨论v5、全部数据/权重/SHA/STOP/claim/未知计数保持。自然度、协调、原neural最终RNG/flags未知。局部pose25反向梯度证据不是新有限质量评分，更不是整体姿态/幅度/表情/协调改善。4567条继承绑定保留，不重哈希封存payload，不改默认推理、不提交推送Git、不操作其它服务器。

## 唯一下一步

`POSE25_NEUTRAL_AMPLITUDE_RESIDUAL_NULLSPACE_CAUSAL_BOUND_JSON_UNIT_OR_CLOSE`：利用本次实际负pose耦合，检验一个**姿态中性的数学幅度方向**是否能去掉局部pose代价而保留两个幅度收益。令a、p、b分别为allmax、pose25、free max在旧八基外的梯度，k=⟨a,p⟩来自本次rawdot减资格投影。定义u=a−(k/‖p‖²)p，则旧八基与pose25对u的一阶响应精确为0，allmax响应为‖u‖²=‖a‖²−k²/‖p‖²。

free max响应⟨b,u⟩=⟨b,a⟩−(k/‖p‖²)⟨b,p⟩，其中pose/free互积未知，须用Cauchy sqrt(‖b‖²‖p‖²)保守界，不能填0或假定同向。一个独立纯JSON单元用新k、旧资格三残差能量/已知amp交叉，Float/80位Decimal检查2×2 PSD、正分母、保留能量/比例和最坏free响应下界。只有两幅度正响应都分辨通过才论证局部两幅度下降且pose25/旧八基中性，否则否证或UNKNOWN。

这不是构造参数向量、激活新基、完整29见证、剂量搜索或有限候选，不重开旧八基域或失败固定证书。0模型/AD/新dot/Gram重解/SLSQP/训练；另冻独立JSON时间、源身份/原资源、全部质量代价、STOP/PythonRNG/无数组模块/退出noaliveSHA及PASS硬门禁。当前无活跃worker、准备队列或新预算。

证据：[实际结果](../../logs/c010_pose_first_residual9_CPU_20261110_v1/readback/result.json)、[pose首测与提前结束](../../logs/c010_pose_first_residual9_CPU_20261110_v1/readback/pose_first_response_and_screen.json)、[即时原始梯度journal](../../logs/c010_pose_first_residual9_CPU_20261110_v1/readback/gradient_02.json)、[源投影与资格](../../logs/c010_pose_first_residual9_CPU_20261110_v1/readback/pose_first_source_qualification.json)、[本单元原生准入审查](../../logs/c010_pose_first_residual9_CPU_20261110_v1/native_readiness_review.json)、[当前恢复](../../logs/c010_pose_first_residual9_CPU_20261110_v1/readback/state_restoration.json)、[独立退出SHA](../../logs/c010_pose_first_residual9_CPU_20261110_v1/independent_exit_SHA.json)、[全部代价](../../logs/c010_pose_first_residual9_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_pose_first_residual9_complete_JSON_20261110_v1/final_state.json)。
