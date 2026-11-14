# C-010 结果与讨论 v91：native条件下的自由G端点law

2026-11-09。承接[v90](2026-11-09-c010-results-discussion-draft-v90.md)唯一单元。冻结源/手工条件概率与原损失分析，没有新下载、模型/数组/权重、AD/数值计算/模拟、远端或预算。

## 结论与减少的不确定性

**自由G的真正clean t=0有f=−x的原目标依据；noise t=1却必须区分纯FM条件均值和完整九项的条件最优动作。** 无条件全局均值可因音频/前缀条件而错；即使知道正确FM均值，原Huber也能使九项最优端点不同。known输出field则没有被当前free-only九项直接识别。

这不是边界wrapper/求解器或训练准入。真正端点law只在相应训练支持上成立，不能直接延伸到生成的off-support stage状态，也不能代替端点极限/完整rollout的质量证据。

## 1. 实际信息和可成立的独立性

写B=KU+PY、X_t=(1−t)B+tZ、V=Z−B。A仅收纳G实际能读到的非当前噪声信息：raw Mel/direct/shared输入、raw私有HuBERT输入、实际person、mask/length/位置、提供U_G，以及从C已知位置可读的U_E。**不加自由GT、隐藏Z_E或E私有隐藏feature。** E/G参数及状态固定为当前抽样之前的常量；理想Z_G、Z_E彼此及对数据/提供前缀随机量独立，外部随机性固定或满足同样独立条件。

冻结配置addHubert/encode_hubert=true、expAddHubert/text/emo=false；E先于G，输入X_E、音频/shared及rawH/person/masked U_E，不读X_G；G有同源raw音频/H及U_G、C。虽然y字典可含free GT，prefix context以mask清零，native C仅known位置选gt。由此E在t=1的free条件是(A,Z_E)函数，没有新的free-data输入。若未来输入/状态改变破坏这一条件，必须保留C条件化，不能照搬简化。

来源见[source_certificate](../../logs/c010_conditional_native_FM_boundary_law_JSON_20261109_v1/source_certificate.json)：flow88–160；Transformer507–546/580–585/748–829；prefix utils101–168；Trainer188–265/343–370/389–507。全为冻结快照，不声称用户当前源码相同。缩放t→1000t→t的FP32、原最终RNG/flags/BN/IO仍未认证；以下共同t为实数law。

## 2. 自由坐标的真正端点：纯FM与原九项

native条件为C_t=K_EU_E+P_E[X_E,t−tF_E(X_E,t,A)]。有限field时，真正t=0有X_G=B_G、C₀=B_E。理想Z_G独立于B_G、B_E和A，因此自由坐标

f*_(FM,0)(x,C₀,A)=E[Z_G−B_G|B_G=x,B_E,A]=−x。

此时预测干净端点X_G−0·f_G=B_G，G Huber和四个时间项不依赖有限field且为0；原FM权重为正，所以**完整原九项对被监督自由G的端点最优也是−x**。只是在训练支持上，并未赋予off-support状态唯一延拓。

真正t=1有X_G=Z_G=x，故始终可写

f*_(FM,1)=x−E[B_G|A,Z_G=x,C₁]。

在上述源码信息/独立性充分条件下，free C₁=Z_E−F_E(Z_E,1,A)，known U_E已在A中，故(B_G及隐藏loss权重) ⟂ (Z_G,C₁)|A，简化成

f*_(FM,1)=x−μ_G(A)，μ_G(A)=E[B_G|A]。

**μ_G(A)一般不是全局E[B_G]**。C₁在信息论上冗余也不意味着其计算feature对有限G无用，不能据此关闭E条件边或重开一致性训练。若E有G未见side input、当前噪声耦合状态或free-label通路，简化不成立；本文不认证原运行态。

完整九项在t=1仍有重要区别：令自由端点动作a=P_G(X_G−f_G)，known端点按U锚定。G相关条件风险是R_G9(a|A)，E-only部分为不依赖a的加法项。若最优动作存在，其集合A*₉(A)对当前x/C₁相同，field形式为

f*_(9,1)=x−a*₉，a*₉∈A*₉(A)。

若集合非唯一，可用噪声挑选并列最优，不能说每个最优输出都必须无噪声依赖。更关键的是，**a*₉未必等于μ_G(A)**：semantic Huber与G angular/tail目标仍活跃，不能把纯FM均值当作联合最优。

## 3. 有known20的合法反例：全局均值为何不够

取两份有限同shape的可见audio输入编码Q=±a、等概率，a>0为符号；每个给定audio条件下Q固定，person固定，桥Z独立。34帧中前20为known，提供U_G/U_E按原prefix context noise .02构造，先于独立Z；free14帧一个G坐标都等于Q，其余free G为0。E free clean0、数学E field0，故t=1 free C=Z_E，known C=U_E。没有给接收器自由GT或Z。

给定实际audio Q和提供U，μ_G(A)=Q；全局自由均值却是0。预测free端点Q并锚定known U，恰等于目标B，所以G FM、Huber、vel/tail/acc/jerk全0，完整G相关九项共同最小。套全局均值给field=x会预测free端点0，该坐标原加权FM严格多(1000/192)a²；正确动作的G auxiliaries为0，错误动作其余项非负，固定E项不能抵消回退。

这是当前信息/known20合同内的**数学输入law反例**，不认证真实WAV、动作自然度或E9可表示性，也没有执行模型。它说明前缀/条件不能在边界公式中被全局均值替代。

## 4. 即使条件均值正确，原Huber也能改变noise端最优

选源码允许的无前缀K=0分支、34帧全有效、固定audio/person/sem=0。一个G坐标b跨帧静态，P(b=0)=3/4、P(b=1)=1/4，其余G clean0；E clean0且数学E field0，native C₁=Z_E独立于b，完整Z_G保留。这是不同于上一known20反例的明确分支，不冒充实际数据。

在t=1设选定G端点跨帧为a，其余端点0，field_i=Z_Gi−a。纯FM条件均值m=1/4。目标与预测各自静态，G四个时间项均0；E-only项固定。原九项G风险恰化为

R(a)=A E[(a−b)²]+B E[h_.1(a−b)]+常数，A=1000/192，B=100/192。

当1/10<a<9/10时，两误差都在Huber线性区，

E[(a−b)²]=a²−a/2+1/4，E[h_.1(a−b)]=a/2+1/5。

全局正FM严格凸；导数2A(a−1/4)+B/2在**a*₉=9/40**为0，且位于该区间。各帧相同严格凸最优加上零时间项给出完整G相关九项全局最小，不是仅计算某个局部点。

相对纯FM均值1/4，端点变化−1/40；未加权平方误差增1/1600，Huber降1/80，按原权重合计

R(9/40)−R(1/4)=−5/1536<0。

因此，**即便oracle给出正确FM条件均值，强制它仍可能排除原九项最优**。这不是训练loss降低等于动作质量改善的证据：人工静态law没有证明实际姿态/幅度/表情/自然度/协调收益，未运行任何数值评估或优化器。

## 5. known输出、端点极限及迁移边界

prefix utils的prediction_frame_mask排除fully known帧的原FM/Huber；anchor_known_prefix在时间差分前把这些输出替换为提供U；future_derivative_mask仍保留终点为free的跨边界导数。因此known**输出field本身**在该输出空间风险中没有唯一端点目标；但known输入context仍能通过网络影响free预测，不能由此说其参数或token没有梯度/价值。

真正端点与端点极限也不同：C_t→B_E需tF_E→0，例如统一L²控制；条件期望极限还需分布/矩稳定性。v89已展示raw支撑收缩时逐t Bayes场极限可依赖消失噪声，不等于真正t=0的−x。不能从点值身份推导全部邻域/生成轨迹的正确性。

与Boundary RF方向相连时，paper τ=1−t且当前field=−paper velocity：原文data τ1的+x对应当前clean t0的−x；原文noise τ0的μ−x对应当前noise t1的x−μ，后者也只先是纯FM公式。无条件mean、完整九项动作、known未监督范围、支持与极限四个问题都须分开，不准立即套双边界mask或subtraction到旧checkpoint。

## 6. 收益、退化、全部代价与未知

| 项目 | 本轮确定与边界 |
|---|---|
| 可用正条件 | 理想独立桥/固定source producer下，clean自由G的−x有原九项on-support依据 |
| 已反证迁移 | 全局均值可错；即使正确FM均值也不是一般九项noise端动作 |
| 姿态/幅度/表情 | NOT_MEASURED；两个人工反例不等于实际动作质量证据 |
| 自然度/协调 | NOT_MEASURED / NOT_ESTABLISHED |
| 研究调用与时间 | 模型/数组/权重/forward/AD/更新/远端0；研究计算/实验准备/LAN传输0秒；本机源/手工/文档协调非零、整轮未全程计时 |
| 完整成本 | 原九项/192分母/mask/sem/bridge/time不变；未估计真实μ，未接wrapper/solver；后续全部stage/E/G/shared/private-audio、参数/状态/BN/EMA/RNG/flags、内存/FLOPs/IO/延迟、准备和运输及全部质量仍须核算 |

I/AT各755更新、v5回退1115/1039/1268、六比较17340代价/30核心/全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原neural最终RNG/flags、IO11/observer UNKNOWN，旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED；v79实际Python/helper退出与quota UNKNOWN；v83准备超限及static helper身份/RSS/IO未知保持。449条前继绑定含重复逐字节核验，不改旧数据/权重/SHA/STOP/claim/null/未知计数或用户改动。

判决：**FREE_CLEAN_MINUS_X_SUPPORTED_FM_NOISE_CONDITIONAL_MEAN_NOT_FULL9_RULE**。没有实现/训练/新预算或准备队列；v79/v83不补plan/修改/执行/重试/v2/regrant，不永久禁训。

## 唯一下一步

**ONE_FINAL_RK4_CLEAN_BOUNDARY_STAGE_CAUSAL_SCREEN**：一次冻结源/手工追踪原50步RK4的最后stage，保留mesh、known U与E分支，推导若仅对最后stage已计算的自由G field应用clean身份时，最终窗输出的精确关系或来源障碍；核clamp、E→G重建和所有RK权重，区分替换值与跳过前向的RNG/状态成本。明确训练on-support身份不能直接担保生成off-support/jerk/幅度。不重跑旧midpoint或v79/v83准备，不改默认求解器/推理，无载荷/模型/AD/数值模拟/远端/实现/训练/新预算。

证据：[final_state](../../logs/c010_conditional_native_FM_boundary_law_JSON_20261109_v1/final_state.json)、[endpoint_laws](../../logs/c010_conditional_native_FM_boundary_law_JSON_20261109_v1/conditional_endpoint_laws.json)、[known20_counterexample](../../logs/c010_conditional_native_FM_boundary_law_JSON_20261109_v1/conditional_mean_prefix_counterexample.json)、[full9_counterexample](../../logs/c010_conditional_native_FM_boundary_law_JSON_20261109_v1/full9_not_FM_mean_counterexample.json)、[quality_cost](../../logs/c010_conditional_native_FM_boundary_law_JSON_20261109_v1/quality_cost_and_boundaries.json)、[next](../../logs/c010_conditional_native_FM_boundary_law_JSON_20261109_v1/next_single_unit.json)。
