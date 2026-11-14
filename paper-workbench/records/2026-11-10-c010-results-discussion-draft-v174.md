# C-010 结果与讨论 v174

2026-11-10；承接[v173](2026-11-10-c010-results-discussion-draft-v173.md)。**实际四目标六互积/条件第九基新单元在模型加载前STOP；0模型、0AD、0新互积、0目标journal。** 全G扩展、聚合八基外能量和第九基29项资格均保持UNKNOWN_UNMEASURED。原worker、合同、SHA、STOP、claim保留，不修复重跑或追回临时值。

## 本次实际执行与失败

激活前冻结同E9/dev0/t=.25/cold及warm34点、固定四目标、阶段4AD/6dot及条件总21AD/74dot/21即时journal、原232保持、固定权重全G范数与条件9Gram/一次19变量SLSQP/全29原guard-quarter-真实L2检验；独立180秒whole/150worker/30退出读回，原CPU4/RSS16GiB/CUDA10/11GiB/input8GiB/output总4MiB单1MiB/family32GiB/startGPU10GiB/RAM16GiB/disk48GiB。准备180秒单计，旧预算不复用。

固定主机身份和源输入SHA/资源预检通过。worker第305行`Original29guardsquartercontrol`却把v172证书继承的v171完整验证行，与v169完整29提议验证行整行比较。两者包含不同提议的change/resolution/quarter比例和是否通过等诊断，不能作为“同一原始成本门”的整行身份。该不适当的守门触发STOP，模型尚未加载。

独立字段审查确认29行的 **key、baseline_value、original_cost_guard、quarter_current_value_limit全部精确相等**，且旧原guard/quarter保持布尔门为真。错误来自校验对象，不能解释为原门漂移、科学负结果或动作退化。原v173的owner覆盖未重复：本次R/ROOT/OUT/P/START各只有一次模块级赋值，资源目录从__file__重取；这不消除新的字段控制错误，也不当作科学成功。

native worker/launcher双exit1，无强停；独立noalive、完整文件清单及SHA读回完成。没有result或coefficient_freeze文件，阶段1/2未到达。源码和schema诊断均不修复旧worker，不改变旧数据，不再启动该科学单元。

## 本轮另完成的机制分析

[warm幅度max端点审查](2026-11-10-c010-warm-max-endpoint-support-audit-v174.md)用既有合法分支元数据与native评分源码，给出新的可检验差异：warm左手all34 max唯一活动帧对15/33，free max为20/33；0..19评分前缀已锚定target，故第15帧对G参数不变。两项均在UNDER分支。

若u_a、u_f分别为15→33和20→33的单位方向，当前局部支路上，dL_all=-100u_a·dp33，dL_free=-100u_f·dp33+100u_f·dp20。前者测固定prefix至自由端点的跨界距离，后者额外包含自由端点20。因此两项“幅度max”不是重复目标，不能从all34误差下降推出free误差下降。共享端点33也不保证同向，因为u_a与u_f不同。

这个结论仅由评分锚定与已分辨活动对决定；它不测G梯度互积，不证明两个端点可由G参数独立移动，也不声称两目标实际冲突。它没有填六个缺失互积、重开固定八基域或解释所有段内抖动。新问题可聚焦为：若存在G梯度冲突，是第20帧额外回传主导，还是第33帧共同端点的不同方向已导致冲突？当前符号未知。

## 收益、退化、未知与全部代价

本轮减少的不确定性有两项：29原门没有发生字段漂移；两项关键幅度max在同点有不同的因果端点支持。没有新增动作质量证据。v172固定八基真实L2域上界.856756293932关闭、v169固定八基L1闭域、旧有限候选关闭及全部负结果均保留。

旧v163全306的166改善/15明确退化/3非零未分辨/122不变及16逐值增加、旧六基负结果、warm左free加速度向量残差负一阶/正有限反转、v165遗漏一阶代价、I/AT负结果与讨论v5基线、全部旧数据/权重/SHA/STOP/claim/未知计数原样保持。自然度、协调、原neural最终RNG/flags仍未知。新增端点源审查不计作姿态、幅度、表情或协调改善。

实际whole退出读回 **3.031秒**，worker STOP **0.688秒**；准备连接/上传/源输入SHA/资源元数据 **4.515秒**，分别记录。协调、实现、审查、失败诊断、手工微分及发布时间未完整计时，非零，不伪报为0或混入研究计时。独立新预算已关闭，余额不自动成为新批次预算。

completion实际报告input hashed 552506 bytes、RSS峰值29462528 bytes、写completion前输出214 bytes；完整读回含stderr 4806 bytes。外部watchdog family峰值18844509531 bytes，worker最终family峰值未随result发布，保持UNKNOWN，不以外部口径替代。当前模型与Torch/NumPy未载入；没有参数状态干预，模型RNG恢复不适用，Python RNG未单独测量不宣称恢复成功，原neural最终未知不回填。

4253条继承绑定逐项保留，不重读封存payload；新增来源、STOP、输出和发布元数据分别绑定。未改默认推理、未提交推送Git、未操作其它服务器。

## 唯一下一步

`WARM_MAX_ENDPOINT20_VS33_G_PULLBACK_CONTRIBUTION_CAUSAL_UNIT_OR_CLOSE`：以新确认的15/33与20/33端点支持为直接依据，在原warm点对free max梯度做20/33端点回传分解，完整free梯度加和控制后，分别核验两项与all34梯度的有符号贡献。若总互积非负，不建立冲突；若共同端点33已负，或20项不足以单独解释总负项，否证/不支持“20端点主导”假说；区间不分辨则UNKNOWN。

这是新的贡献归因单元，不修复重跑本轮Gram6/第九基单元，不扩基、不做SLSQP或参数/有限候选，不加训。整个工作单元须一次准备到可执行，激活前另冻同点、至多4个G VJP/3dot、原有additivity数值容差/Float-Decimal完整控制、全部质量代价、独立时间与原资源、停止恢复退出noaliveSHA；当前无活跃worker、准备队列或新预算。工程成功不当作因果符号或动作质量证据。

证据：[原STOP](../../logs/c010_actual4_derived9_CPU_20261110_v1/readback/completion.json)、[字段来源诊断](../../logs/c010_actual4_derived9_CPU_20261110_v1/source_failure_diagnosis.json)、[端点支持收据](../../logs/c010_actual4_derived9_CPU_20261110_v1/endpoint_support_audit.json)、[独立退出SHA](../../logs/c010_actual4_derived9_CPU_20261110_v1/independent_exit_SHA.json)、[全部代价](../../logs/c010_actual4_stop_endpoint_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_actual4_stop_endpoint_complete_JSON_20261110_v1/final_state.json)。
