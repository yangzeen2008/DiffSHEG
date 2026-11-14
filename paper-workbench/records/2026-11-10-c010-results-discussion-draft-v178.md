# C-010 结果与讨论 v178

2026-11-10；承接[v177](2026-11-10-c010-results-discussion-draft-v177.md)。**LAN窗口筛选已写出但仍不决定固定证书；条件分支在新增AD前STOP。** 原worker/合同/SHA/STOP/claim保留，不修复重跑。新增AD、互积、梯度journal、最终固定证书检查均0；实际两响应/a9、新9域关闭或可行性仍UNKNOWN。

## 新写出的部分窗口证据

激活前冻结同原E9/dev0/t=.25/34帧点、原29 guard/quarter/请求真实L2、原58非负权重、新已资格残差9几何、准确三个来源记录字段，以及JSON筛选+仅必要时3G VJP/2dot/3journal完整条件通路。窗口包在任何模型加载前写出：

| 项 | Float区间 |
|---|---|
| guarded关闭要求的abs(a9)阈值 | [0.46800582591230006, 0.4680092620773682] |
| 两已知max贡献之和 | [58.55936651776348, 58.5594237517634] |
| 两未知单位基响应用完整梯度范数界后的a9包络 | [−83.89391893649737, 201.01270920602425] |
| 同包络对应固定证书margin界 | [0.8567539682992745, 199.22703338546097] |

独立80位有向Decimal窗口[0.4680058259124450…,0.4680092620772232…]同资格；所有29原域字段、58权重、来源记录norm/energy/None/geometry在模型前已核验。边界来自q9=q8+a9²和beta·(1−guard)−b，guard1.01e−8保持。当前粗界既不能关闭，也不能证明固定证书必不能关闭；未知两项是否足以抵消约+58.56已知项，尚无实际测量。

该文件是**即时部分筛选journal，不是完整新9维最终证书或实际a9观测**。不能从“窗口存在”推出实际参数域可行，也不能把margin上界很大当反例或动作退化。旧58权重里的零项未从原29质量约束删除。

## STOP及执行门禁错误

早期`selected`保存已校验的三个来源记录dict；旧原生trainer方法提取段随后将同名模块变量赋为`{'backward_G'}`集合。第746行条件测量入口读取`selected['records']`触发TypeError，尚未执行任何G VJP。

**补充scope_review.py在启动前已经exit1，明确指出selected冲突；协调调用没有以该失败退出码阻断后续run.py，仍启动了原生分支。这是我的执行门禁错误。** 不是自动审批拒绝，也不是缺少用户授权；不以冻结时较早的AST PASS覆盖随后失败的scope审查。scope_review的PASS收据不存在，原失败源码和未通过检查一并保留。

不修正并重跑本worker。进一步原生插桩暂不具备准入条件：来源记录必须隔离到函数或私有不可重绑命名空间；启动器须绑定全部必要审查的哈希与PASS状态；负向metadata fixture必须证明失败/缺失审查不能启动任何原生进程；随后仍需新的因果问题及完整独立合同。这些是技术解除条件，不向用户反复索要开始/继续，也不构成永久禁训。研究继续转向不依赖该插桩的独立JSON界分析。

## 实际调用、恢复和所有代价

仅192.168.50.158原主机/account/fingerprint。独立新180秒whole/150worker/30退出读回、准备180秒单计；原CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output总4MiB单1MiB/family32GiB/startGPU10GiB/RAM16GiB/disk48GiB不扩大。1窗口筛选，1模型/1 checkpoint、4 feature数组+7 label数组、2随机张量，2原基点native前向/2完整9项loss、4 canonical FK/4 Torch FK；0新AD/dot/gradientjournal/最终dual/SLSQP/优化器/参数干预/更新/原Q/新FD/finite质量。

whole退出读回 **9.062秒**，worker STOP **6.125秒**；准备连接/传输/源SHA/资源元数据 **4.375秒**，分别记录。实现、协调、scope审查、失败诊断和发布未完整计时，非零。新预算已关闭，余额不转下一批。

input hashed 1899362752 bytes、RSS峰值2158534656 bytes，写completion前输出39826 bytes，完整读回45173 bytes。外部watchdog family峰值18845158303 bytes；worker最终family/CUDA allocated/reserved峰值未发布，UNKNOWN不回填。

当前Python/NumPy/CPU/CUDA RNG、flags、platform cache恢复通过，状态回读模型前后SHA相同且无参数干预；最终全参数/requiresgrad/空.grad守门未到达，整体该门UNKNOWN_UNREACHED，不以状态SHA或源码推断冒充完整门。native双exit1、无强停、独立noalive及逐文件SHA读回完成。旧原neural最终RNG/flags未知保持。

v175完整max正互积、v176两个残差非零及正交叉、原固定八基L1/真实L2闭域均保持；旧166改善/15退化/3非零未分辨/122不变及16raw增加、旧六基负结果、warmfree加速度向量残差一阶/有限反转、遗漏成本、I/AT负结果与讨论v5、全部旧数据/权重/SHA/STOP/claim/未知计数保留。自然度和协调仍未知，任何代码或筛选成功均不计为动作质量改善。4444条继承绑定原样保留，不重哈希封存payload；不改默认推理、不提交推送Git、不操作其它服务器。

## 唯一下一步

`PROJECTION_AWARE_TWO_UNKNOWN_RESIDUAL_NORM_ENVELOPE_JSON_UNIT_OR_CLOSE`：新纯JSON分析，用旧两个指定遗漏目标能量E_i、已实际29×8响应a_i和资格8Gram逆，独立Float/80位Decimal求Pii与八基外残差能量E_i−Pii。由于b9是单位且正交于8，有|R_i9|≤‖(I−Proj8)g_i‖，可替代本次较松的完整梯度范数界。只更新两个未知响应的保守界，检验a9包络及固定证书margin是否足以决定关闭/必不能关闭或仍UNKNOWN。

这使用本次新窗口journal，不恢复旧临时值，不重跑失败四残差三角/Gram6/完整29提议/条件原生单元。0数组、模型、AD、新互积、基、SLSQP、参数候选、finite或训练；原29质量门和58权重不变。另冻完整独立JSON时间、源身份、原资源与STOP/Python RNG/模块/noaliveSHA后执行。原生插桩解除条件未验证前不再启动原生AD；当前无活跃worker、准备队列或新预算。

证据：[部分窗口journal](../../logs/c010_residual9_two_moment_CPU_20261110_v1/readback/certificate_window.json)、[原STOP](../../logs/c010_residual9_two_moment_CPU_20261110_v1/readback/completion.json)、[失败scope检查源码](../../logs/c010_residual9_two_moment_CPU_20261110_v1/scope_review.py)、[变量重绑定与执行门禁诊断](../../logs/c010_residual9_two_moment_CPU_20261110_v1/source_failure_review.json)、[当前恢复](../../logs/c010_residual9_two_moment_CPU_20261110_v1/readback/state_restoration.json)、[独立退出SHA](../../logs/c010_residual9_two_moment_CPU_20261110_v1/independent_exit_SHA.json)、[全部代价](../../logs/c010_two_moment_stop_window_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_two_moment_stop_window_complete_JSON_20261110_v1/final_state.json)。
