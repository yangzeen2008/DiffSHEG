# C-010 结果与讨论 v214

2026-11-10；承接[v213](2026-11-10-c010-results-discussion-draft-v213.md)。**固定正通道权在无限容量主项中不改相同基础权重下的条件最优目标，但这不能推广为有限网络、完整九项或历史训练不受影响。** 本轮的新增边界是：不假设共同帧/样本权S已被网络完全观测，也能比较正通道因子；目标此时是E[SU|Z]/E[S|Z]，不自动是普通E[U|Z]。0模型/新动作观测，所有旧退化与未知保持。

## 原文、旧结论和本轮自推的分界

已核验Lipman等《Flow Matching for Generative Modeling》v2：§3式5定义回归目标，§3.1式8给出后验混合场，§3.2式9/Theorem2及附录A说明匹配FM/CFM目标的等价条件。**它比较相同metric的FM/CFM，不是说改输出权重后梯度相同。** [原始arXiv HTML](https://arxiv.org/html/2210.02747v2)。

PDF请求受工具大小限制，OpenReview出现访问挑战，均未绕过；官方HTML可读并已核对上述位置。只绑定本轮阅读笔记SHA，**没有原论文二进制SHA**。加权条件风险扩展和以下反例均是自身推导，不归为论文已给定理。

[v42](2026-11-09-c010-results-discussion-draft-v42.md)早已证明已知信息/自由mask下主项相容性，并给出完整九项不相容的直接构造。**本轮不把基本固定正权相容性或“辅助项可改目标”算作新发现，也不重跑v42原构造。** 这里的小有理反例只作新比较边界控制；新增共同隐藏基础权S的安全比较、明确有限参数限制和原文归因，与v210实测权重改梯度不矛盾。

## 自推条件风险及安全的mask边界

记Z为实际观察(t,xt,c)，U为回归标签，所需二阶矩有限，W(Z)是有限、严格正的对角权，预测函数不受有限参数共享限制。自身条件二次展开给出：

`R_W(v|Z)−R_W(mu|Z)=(v−mu)^T W(Z)(v−mu), mu=E[U|Z]`，输出梯度`2W(Z)(v−mu)`。

故理想输出最小点不变，梯度/曲率可以变；这不是两个权重方案的参数梯度相同。v210 G梯度cos **0.37108190204254343**是已测局部优化几何差异，本轮仅引用其元数据，不重算/读梯度payload。

实际primary另含valid/free mask及帧/样本归一化。**未证明这些metadata全部被实际网络观察，不能直接把它们当Z可测。** 更安全的坐标论证：共同基础权S≥0，两方案只改变正因子w(Z)，令A=E[S|Z]>0、B=E[SU|Z]、Q=E[SU²|Z]。则

`A R_w(v)−w(AQ−B²)=w(Av−B)²`，最优`v=B/A`。

S即使与未观测GT相关，只要两方案S相同，正通道因子仍约掉；但B/A不一定等于普通条件均值。这一比较不需要捏造mask可测性，也没有估计真实A/B/Q。若A=0，该坐标无主项识别保证。实际归一化统计视作预先固定，不推跨数据重估统计后的泛化结论。

两多项式由独立构造的风险展开/均值处风险相减与平方多项式乘法，逐整数系数比较；不是浮点loss相等性证书。6个精确有理控制包含驻点和反例：

| case | 精确结果与边界 |
|---|---|
| positive_fixed_metric | {"unweighted_mu": "1", "weights": ["2", "7"], "roots": ["1", "1"], "unique_output_optimum": true} |
| changed_target_dependent_weights | {"unweighted_root": "1", "weighted_root": "3/2"} |
| singular_mask | {"two_minimizers": [["0", "2"], ["0", "999"]], "second_coordinate_unidentified": true} |
| finite_shared_parameter_outputs_theta_theta | {"target": ["0", "2"], "unweighted_theta": "1", "weighted_theta": "3/2"} |
| extra_loss_primary_w_theta2_plus_theta_minus2_squared | {"w1_root": "1", "w3_root": "1/2"} |
| unchanged_hidden_or_target_dependent_baseS | {"baseS": ["1", "3"], "positive_coordinate_factors": ["2", "7"], "same_roots": ["3/2", "3/2"], "ordinary_unweighted_mean": "1", "mask_observability_not_needed_for_metric_comparison": true} |

特别是相同隐藏S=[1,3]、标签[0,2]等概率时，w=2或7都给3/2，而普通均值为1；不同隐藏target-dependent权若从[1,1]改成[1,3]则目标可移位。**“共同基础权”与“改变target-dependent权”不是一回事。**

## 实际源码适用范围

冻结trainer/safety/prefix/flow及v210protocol纯AST核验8角色：原normalized主项192分母、expr_weight=1、1000scale；替代项仅141G使用sigma²/mean(sigma²)，正性源guard与E权保持；同valid/free mask及_masked_batch_mean归一化不变。known-prefix零权由conditionmask决定，不能说全192×34支撑正定。这里论证的是正expected-baseweight坐标上理想主项的比较。

E9实际原配置激活八辅助项：姿态vel1000/acc500/jerk100/tail250、表达vel1000/acc500/jerk100、x0 Huber100；有sem+1的重构及角映射/tail等，完整final_loss不是primary替代写法。因此**有限共享参数或完整9项最优点不变性不成立为一般保证**。源码只是资格，不代表真实数据的辅助项梯度正负已测。

论文使用noise→data记号，库中xt=(1−t)x0+tZ、target=Z−x0是data→noise约定。本轮条件二次论证不依赖时间方向，不把两边ODE字面等同；原文正密度/换积分等条件也未被认证适用于masked端点，未宣称输运/采样正确性或“取条件均值就会幅度塌缩”。

本轮减少的是**“固定通道归一化权自身必然改变理想回归目标、从而直接导致缩水”**的推断空间。它仍允许实际容量/优化/辅助项的影响，不能判历史主因；也不能因理想不变性而忽略v210实际权重干预的收益与退化。v213的96D/24A异质水平、v211成对39DOWN141UP/raw144升/cos25降、v210原baseline退化、I/AT及v5均原样保留。v212缺失pair和失败参数继续UNKNOWN。

## 全部成本与收束

仅固定.158/原账户/SSH指纹、初始无研究Python。4审查、21source变异/9依赖删除/8gate负fixture先过；纯AST不执行原Torch模块。新CPU30whole15worker15exitsoft12forecast8、CPU1/RSS256MiB/input2MiB/output2MiB单1MiB/family32GiB/freeRAM16disk48GiB/prep180分计。

whole **3.329秒**、worker **0.984秒**、退出回读 **1.204秒**；准备传输 **2.875秒**、初始probe **1.766秒**、文献访问区间 **42.619秒**分别列账。后续源码思考/工程协调发布未全计时非零；旧3小时/失败余额不carry，无下一预算。

实际8source/2polynomial/6rational/1文献笔记，0model/checkpoint/数组/AD/FK/FD/solver/候选/端点/ODE/训练/持久更新，无NumPy/Torch。输入hash 211874bytes；completion前输出13939、全部11输出15039bytes。RSS峰/最终26652672/26243072bytes；worker/external family峰18846492389/18846239092bytes分列、两次family检查。

PythonRNG未变、无数值库/末次资源PASS，native双0/noforce/noalive/11输出SHA。6487继承绑定、旧数据权重SHA/STOP/claim和所有未知计数保持；不改默认推理、不commit/push/其它服务器。0新模型质量，自然度协调与原neural/v194/v188最终RNGflags未知不补写。

## 唯一下一步：实测固定基点的主项/辅助项局部作用

`NATIVE_FIXED_BASELINE_PRIMARY_AUX_FULL9_GPRIVATE_GRADIENT_CONFLICT_ZERO_UPDATE_AUDIT`：新假说是**原八辅助项聚合的G-private梯度与normalized primary梯度内积为负**。不能凭本轮精确反例推断真实数据该符号；先测量，不设计候选/加训。

原E9/dev0/34/t.25/cold0warm20/.2/.8/YZ/sem/person/context和baseline clean SHA严格匹配，两根native各一次原full9。用原8辅助tensor求和，测N/aux/full9三次Gprivate VJP，并记录gfull−(gN+gaux)的浮点反传闭合差；不能假装加法在实际backprop严格结合。主项VJP是这个**新完整梯度相互作用问题的必要配对控制**，校准既有v210梯度SHA/范数；不是独立复跑旧研究，不读旧梯度payload或封存输出。

保留全部分层九项标量与当前旧306/cos/退化；记录实际表示梯度SHA、norm、内积/余弦，符号用向外FP64归约误差界判断，界不足留UNKNOWN。3AD/2native/2full9/1model1checkpoint，上限0参数安装/提议/optimizer更新/FK/physicalFD/ODE；E/shared参数固定，模型buffer/gradflags/RNGflags/platform/hooks完整收束、native双退出/noalive/SHA。没有新动作306/cos评估，所以即使内积负也只是固定基点目标相互作用，不是历史因果或联合质量。

4源审查/完整闭包负fixture先过，一次新180whole150worker15exitsoft120forecast60/CPU4RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32/freeGPU10RAM16disk48/prep180分计，失败不可变STOP不重试。Hfalse只关闭此局部冲突命题，不推目标空间不可行或旧路线获准。**本轮不启动、不发下一预算，不重开旧固定候选。**

证据：[原文核验笔记](../../logs/c010_weighted_target_scope_CPU_20261110_v1/literature_note.json)、[精确证书](../../logs/c010_weighted_target_scope_CPU_20261110_v1/readback/weighted_target_certificate.json)、[实际源码范围](../../logs/c010_weighted_target_scope_CPU_20261110_v1/readback/source_qualification.json)、[全成本](../../logs/c010_weighted_target_scope_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[下一单元](../../logs/c010_weighted_target_scope_complete_JSON_20261110_v1/next_single_unit.json)、[完成入口](../../logs/c010_weighted_target_scope_complete_JSON_20261110_v1/final_state.json)。
