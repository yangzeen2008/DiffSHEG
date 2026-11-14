# C-010 结果与讨论 v92：原RK4最后stage的clean边界替换

2026-11-09。承接[v91](2026-11-09-c010-results-discussion-draft-v91.md)。一次完成冻结源stage/前缀/条件/输出/调用追踪及手工正反例；没有改源码、求解器或默认推理，没有模型/数组/权重、AD/数值模拟、远端或新预算。

## 结论与减少的不确定性

**只在最后stage完整前向之后替换自由G场值，确切是对整段自由G输出加一个残差形状的推移，不是平滑器或幅度标定。** 冻结配置中release/repair关闭，最终输出差为α·M(z+k₄)，α=−h/6；理想均匀50步是1/300，但这不是实测FP32系数或历史神经运行证明。

最后stage的E场值在t=0不进入G的native endpoint重建，但E仍被计算并影响自身最终更新。替换已算出的G值与跳过前向不是同一实验。更重要的是：满足真正数据支持上的clean法则，也不能担保生成off-support状态使用−x会改善质量；已给source可实现的零场恶化例，以及相反方向的连续场例。实际E9终端残差、动作质量和原最终RNG/flags仍UNKNOWN。

## 1. 实际stage与后处理

[source_certificate](../../logs/c010_final_RK4_clean_boundary_stage_JSON_20261109_v1/source_certificate.json)核对flow_matching.py29–57/166–332/335–468和Transformer748–857。配置50步RK4、gesture141/total192；inpaint各stage把known部分夹持为(1−t)U+t·noise_for_gt，noise_for_gt单独固定抽样。最后k₄在t_next=0的stage状态上调用model，known部分此时恰为提供U。

原代码随后完成RK更新，final hard-replace known U，再调用release blend与rotation repair。**冻结配置fm_transition_blend=0、fm_rotation_speed_limit_deg=0、fm_rotation_smoothing_strength=0使两后处理均按guard返回原值。** 这解释了本次返回张量的可写精确式；没有认证原neural最终实际flags。若运行态打开后处理，则只保留其前面的关系，不能把非线性Post后的差也说成同一线性式。

这里source变量gt是提供的轨迹U，可能来自预测历史，不当作偷偷可见的真未来。No-inpaint路径K=0也适用相应式子；Euler路径没有t=0的现成k₄调用，因此不是本单元的干预对象。

## 2. 保留全部调用的精确输出关系

令K为known mask，P=I−K，S_G选择G通道，M=P S_G；h=t_next−t_curr<0。x为最后一步t_curr夹持之后的状态，前三个RK stage仍是原调用。第四stage输入为

z=clamp₀(x+h k₃)=KU+P(x+h k₃)，k₄=F(z,0)。

完整joint k₄照常计算后，才把free G条目换成−z_G：

k′₄=k₄−M(z+k₄)，r=M(z+k₄)。

原raw更新y_raw=x+(h/6)(k₁+2k₂+2k₃+k₄)，所以

y′_raw−y_raw=−(h/6)r。

final known硬替换不影响已在free子空间的r，且冻结后处理为identity，故返回窗

**y′−y=αr，α=−h/6>0。**

理想实数均匀50步h=−1/50，α=1/300。原torch.linspace/.item()的实际最后h未测，FP32各加乘舍入亦不允许把此实数差当逐位回放。正号很关键：反向积分下，这是沿z+k₄的正向推移，不是直接把输出向−z拉回。

RK stage是**flow-time索引，不是动作帧索引**。M对所有free G帧起作用，原34帧known20时包括14个free帧及lookahead，不仅最后一个动作帧。原长序列的commit/crop/stitch/feedback及60帧指标没有在此被分析，不能把单窗tensor差等同完整动作收益。

## 3. E→G与程序成本

原最后joint仍先做shared audio、E及G。有限实数field在t=0给C_E,free=z_E−0·F_E=z_E、known C=U_E，故此G条件值不直接含E场预测值；但E场k₄,E仍用于自身RK更新，不能跳掉整joint却声称E未变。

按“前向完整后替换值”定义，原50×4=200个joint调用均保留，active addHubert配置下shared/E/G及私有E/G HuBERT也各200；没有额外model forward。新negation/mask/update有尚未测量的kernel/内存/延迟成本。**这些是source手工计数，本轮实际前向为0。**

若另做“跳过末G”则可能变成E/shared200、G/private-G199，但它需要不同程序，并可能改变BN/dropout/RNG/flags/observer。整joint跳过则连k₄,E也缺失，已非该干预。sampler的no_grad并不认证eval状态；原最终RNG/flags不能由源计数补齐。两假想分支只共享到已算完末joint的调用历史，不认证改变输出后长序列的后续状态/调用数。

在本冻结后处理条件下，该返回窗所有E值和known前缀恰保持；没有声称未来窗口/最终组装也因此等价。

## 4. 为什么有效训练端点法则仍不保证改善

v91的−x是训练真正clean支持上的最优自由场，并非生成z的off-support oracle。对任何固定归一化目标Y，

||y′−Y||²−||y−Y||²=2α〈y−Y,r〉+α²||r||²。

没有实际数据/前向见证时，alignment项符号未知。α小不提供收益方向，也不认证物理角度、幅度、表情或协调。

**可由源码参数空间实现的负例：** 真clean G为0，若有known则提供U=0；G最终Linear权重/bias为0给F_G≡0，E保持固定0。它在真正训练clean支持x=0满足F_G(0,0)=0=−0。任一非零free末步状态x却有所有k_i=0、z=y=x、r=x；换末k₄后

y′=(1+q/6)x，q=−h>0。

到0的归一化平方误差与原坐标Huber均严格增大。此例不需要新模型执行或猜测未知GT；零readout是源码允许函数，**不是实际E9**。身体旋转周期/物理jerk、协调及原九项总质量不从raw MSE替代推断。

**相反方向例：** 抽象连续标量free场F(x,t)=−2x也在true clean0满足训练端点law，E分支保持。原四stage给

z=x(1+2q+2q²+2q³)，

y=x(1+2q+2q²+4q³/3+2q⁴/3)，r=−z。

替换后

y′=x(1+11q/6+5q²/3+q³+q⁴/3)。

x>0、q>0时0<y′<y，故相对该baseline的平方误差下降，但不意味着比输入状态更好。没有认证这个抽象线性场是当前Transformer权重，亦不作动作质量结论。两例只完成这项干预的因果符号筛查，不重复旧midpoint探针或做数值模拟。

对任何raw线性时间差分/帧对差算子D，还精确有D(y′−y)=αD(r)，其平方范数变化同样含符号不定的alignment。因而该操作是residual-shaped nudge，不是频率低通、统一缩幅或全指标校准；physical angular指标和跨窗组装只会增加需要核验的非线性环节。

## 5. 原目标、收益/退化和全部未知

| 项目 | 本轮证据与边界 |
|---|---|
| 减少的不确定性 | 找到真正t0 k₄、known夹持/后处理guard，给返回tensor精确式，拆开E数值边与执行成本 |
| 潜在收益 | 存在无额外model调用的可识别局部因果量αr；尚未测量 |
| 退化 | 支持上有效的clean law仍可在生成状态恶化端点MSE/Huber；符号不定，不保证平滑或幅度 |
| 姿态/幅度/表情 | NOT_MEASURED；raw MSE反例不是人体动作或完整指标结果 |
| 自然度/协调 | NOT_MEASURED / NOT_ESTABLISHED |
| 原九项 | FM1000、G vel1000/tail250/acc500/jerk100、E vel1000/acc500/jerk100、Huber100、192分母/mask/sem保持；没有因只看终端量删项 |
| 调用/时间 | 模型/数组/权重/forward/AD/更新/远端0；研究计算/实验准备/LAN传输0秒；本机source/手工/文档协调非零、整轮墙钟未全程计时 |
| 未来代价 | 参数/状态/BN/EMA/RNG/flags、全部E/G/shared/private-audio、内存/FLOPs/IO/latency、准备/双向运输及全部质量仍需冻结 |

实际terminal r的范数/方向/与误差alignment、stage状态/numeric h及完整输出变化均UNKNOWN。I/AT各755更新、v5回退1115/1039/1268、六比较17340代价/30核心/全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原neural最终RNG/flags、IO11/observer UNKNOWN，旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED；v79实际Python/helper退出与quota UNKNOWN；v83准备超限及static helper身份/RSS/IO未知保持。465条前继绑定含重复逐字节核验，不改旧数据/权重/SHA/STOP/claim/null/未知计数或用户改动。

判决：**EXACT_LAST_STAGE_RESIDUAL_NUDGE_IDENTIFIED_NO_QUALITY_GUARANTEE**。无实现/训练/预算/准备队列，不改默认solver或推理；v79/v83不补plan/修改/执行/重试/v2/regrant，不永久禁训。

## 唯一下一步

**ONE_NATIVE_CONDITIONAL_SCORE_RESIDUAL_IDENTIFIABILITY_REVIEW**：在正flow time、native E固定条件下，手工从条件Gaussian密度推导自由G的score/field residual关系，区分对固定C的偏导与重算C的总导数，检验原九项field相对纯FM最优的偏差会怎样放大，以及残差是否具有几何纠错解释。保留完整X_G、known/free、off-support与低时间范围，不建设target-free质量gate或SDE/score sampler，不重复E残差平稳性/不可约、Hessian、日程阈值、端点law或本RK代数。无模型/数组/AD/数值模拟/远端/实现/训练/新预算/默认修改。

证据：[final_state](../../logs/c010_final_RK4_clean_boundary_stage_JSON_20261109_v1/final_state.json)、[stage_relation](../../logs/c010_final_RK4_clean_boundary_stage_JSON_20261109_v1/final_stage_exact_relation.json)、[cost_state_trace](../../logs/c010_final_RK4_clean_boundary_stage_JSON_20261109_v1/cost_state_and_E_G_trace.json)、[quality_counterexamples](../../logs/c010_final_RK4_clean_boundary_stage_JSON_20261109_v1/last_stage_quality_counterexamples.json)、[quality_cost](../../logs/c010_final_RK4_clean_boundary_stage_JSON_20261109_v1/quality_cost_and_boundaries.json)、[next](../../logs/c010_final_RK4_clean_boundary_stage_JSON_20261109_v1/next_single_unit.json)。
