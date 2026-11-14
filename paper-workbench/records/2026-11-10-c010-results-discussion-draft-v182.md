# C-010 结果与讨论 v182

2026-11-10；承接[v181](2026-11-10-c010-results-discussion-draft-v181.md)。**新实测的pose25—幅度局部冲突可在数学上投影消除，同时两个warm左腕幅度max仍有保守的一阶下降方向。** 未知pose—free幅度互积取整个对称Cauchy界后结论仍成立，无需假定该互积为零或补测。这里证明局部梯度几何，未构造参数方向或测动作质量。

## 可证伪命题与来源控制

令S为旧八基空间，a=(I−ProjS)g_allmax、p=(I−ProjS)g_pose25、b=(I−ProjS)g_freemax；定义u=a−(k/Ep)p，其中k=〈a,p〉、Ep=‖p‖²。v181已直接实测幅度残差方向的pose25响应为负，沿原幅度下降方向会增加该姿态标量一阶成本。这份新直接证据是本轮约束感知投影假说的依据；旧八基闭域与失败固定九维证书不重新论证。

本轮只读五个已发布、非封存JSON，冻结model SHA、baseline/regularity、梯度norm/energy/None/geometry同一性及原幅度互积来源SHA；raw新互积减已资格八基投影项，精确重建v181双精度R_pose9区间，未用中点。Ea、Eb继承v176，Ep继承v179并与v181实际pose梯度能量绑定。全程仅授权LAN计算，0模型、AD、新实测互积或动作数组。

## LAN有向区间结果

| 量 | Float保守区间（完整80位Decimal见证据） |
|---|---|
| 新残差互积k | [-8.113442778090905, -8.113437067991555] |
| 投影系数k/Ep | [-25.686123486321858, -25.68610366592371] |
| 去除的幅度梯度能量k²/Ep | [208.40258561537914, 208.4028930972493] |
| 保留能量Eu=Ea−k²/Ep | [37505.386086124294, 37505.42162535693] |
| 梯度能量保留比例Eu/Ea | [0.9944731639071654, 0.9944750352721278] |
| 方向范数保留比例 | [0.9972327531259516, 0.9972336914044411] |
| 未知〈p,b〉的对称Cauchy界 | [-127.58272095361723, 127.58272095361723] |
| 最坏〈b,u〉 | [16406.737351574982, 22960.992764115716] |

Ea、Ep、Eb下界均严格正；新2×2 Gram行列式双精度与PSD一致。Eu下界37505.3860861远大于energy guard .00037713835；〈b,u〉下界16406.7373515远大于cross guard .00022961003，独立Float/80位有向Decimal同判据通过。按定义，u对旧八基及g_pose25的一阶响应精确为零，g_allmax响应=Eu>0、g_freemax响应=〈b,u〉>0，因此−u使两个幅度max成本在该点一阶下降。未测〈p,b〉仍UNKNOWN；Cauchy界已覆盖其全部可能符号。

单位方向的正梯度响应：allmax [193.6630736256251, 193.66316538091837]，freemax [84.71790347588491, 118.56154265372336]。未选择步长或剂量。这些是原点梯度响应，不是实际生成动作的变化量。

**约99.4473%指梯度残差能量保留，不是动作幅度保留率或质量收益。** 一阶pose25中性也不等于全部姿态、表情或协调不变；更不保证有限更新不退化。旧warm free加速度向量的一阶/有限反转正是不能跨越该边界的既有证据。本轮未识别历史训练或FM段内抖动的主因。

## 收益、退化、未知与全部代价

减少的不确定性是：消除已实测pose25局部代价是否必然毁掉两幅度max下降能力？保守答案是否定的。它为约束感知修正提供直接数据支撑，且避免为这个限定结论再测pose—free互积。其它28项中未被数学恒等式覆盖的响应、完整29项联合可行性、有限精度参数更新后质量，以及整段幅度/姿态/表情/自然度/协调，仍无新改善证据。

独立新30秒whole/15worker/15退出读回；CPU1/RSS256MiB/input4MiB/output总单1MiB/family32GiB/freeRAM16GiB/disk48GiB、准备180秒单计，无CUDA。仅固定192.168.50.158/account/fingerprint，3审查源hash PASS硬门禁、6无进程负fixture先通过再连接激活；旧失败worker不修改重启。

whole退出读回 **3.485秒**、worker **1.141秒**、准备连接/传输/源SHA/资源元数据 **2.641秒**分计。协调、实现、审查、fixture和发布未完整计时，非零。输入JSON 122580 bytes，RSS峰22364160 bytes；worker family峰18848786267 bytes与外部watchdog峰18848750440 bytes分别保留，写completion前输出8109 bytes，全部读回8818 bytes。Python RNG未变、数值数组模块未导入，worker/launcher native双0、无强停、独立noalive/输出SHA通过。0模型/AD/FK/新dot/Gram分解或逆解/SLSQP/参数向量/候选/finite/更新/原Q/训练。

4624继承绑定逐项原样保存、不重哈希封存payload。I/AT与讨论v5负基线、旧八基L1/真实L2闭域、固定九维证书失败、旧全306成本166改善/15退化/3非零未分辨/122不变与16raw增加、旧六基结果、warmacc有限反转、全部权重/SHA/STOP/claim/未知计数保持。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN_PRESERVED，当前纯JSON成功不回填旧原生guard未知。默认推理与Git不变；预算已收束、不带入下一单元。

## 唯一下一步

`POSE_AWARE_TWO_NEW_COLUMNS_FULL29_LOCAL_L2_WITNESS_SINGLE_NATIVE_UNIT_OR_CLOSE`：基于本轮新的pose感知修正证据，在同一点一次完成**旧8加allmax/pose25两梯度列的完整29响应与原L2局部见证检验**。补测缺失两列，保留全部232旧单元、原29 key/guard/quarter及原请求L2 cap；上限31G VJP/58dot/31即时journal/2CPU bank。整个命名空间隔离的模型→完整矩阵→一次SLSQP提议→Float/80Decimal29项与100项Gram范数资格通路先做到可执行，审查与全负fixture通过、另冻<=180秒/原资源/退出恢复合同后才激活，不能只留准备队列。

一次SLSQP最多200迭代、确定初值/解析Jacobian/一次预声明headroom，无重启、裁剪、增cap或反馈剂量。仅完整29门和真实参数L2范数双精度全通过才称局部见证，否则UNKNOWN，不据solver失败称不可行。该10维新单元不是修复重跑旧9维失败worker，旧8闭域及固定9失败证书保持；0实际参数方向候选、FP32 finite或训练。本轮不发下一预算、不留活跃worker/准备队列。

证据：[LAN双区间](../../logs/c010_pose_neutral_amp_CPU_20261110_v1/readback/result.json)、[冻结合同](../../logs/c010_pose_neutral_amp_CPU_20261110_v1/complete_contract_receipt.json)、[启动审查](../../logs/c010_pose_neutral_amp_CPU_20261110_v1/activation_review.json)、[退出SHA](../../logs/c010_pose_neutral_amp_CPU_20261110_v1/independent_exit_SHA.json)、[全部代价](../../logs/c010_pose_neutral_amp_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_pose_neutral_amp_complete_JSON_20261110_v1/final_state.json)。
