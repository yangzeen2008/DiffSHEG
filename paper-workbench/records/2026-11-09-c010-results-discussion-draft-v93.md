# C-010 结果与讨论 v93：native固定E条件下的G score与残差

2026-11-09。承接[v92](2026-11-09-c010-results-discussion-draft-v92.md)唯一单元。冻结源及手工条件Gaussian密度推导，无模型/数组/权重、AD/Jacobian计算、符号程序/数值模拟、远端或新预算。

## 结论与减少的不确定性

**正时间的正确条件score对应x+(1−t)f_FM，而不是把末stage的x+f直接拿来解释。** 必须固定native E条件，且f_FM是相同E producer下的纯FM条件均值。原九项最优field也可能不同；换算score会产生−(1−t)/t倍field偏差，本轮给出了正时间的完整原Huber反例。

真正t=0的x+f没有自动score含义；即使正t的精确残差为0，也可位于多模态密度的mode轴低谷。不能用其范数当几何距离、动作质量或新target-free gate，不能把v92末stage推移叫作已认证去噪。实际E9 calibration/动作指标仍UNKNOWN。

## 1. 源信息、known/free与条件密度

固定0<t<1，ℓ=1−t，只对valid自由G坐标x求偏导。完整raw X_G仍保留；known raw G可并入固定条件，因为在理想law中它只含提供U和独立的known噪声。A包括实际G可见raw音频/私有输入、person、mask/length/位置和提供前缀，不添加自由GT、Z_E或E私有隐藏量。

[source_certificate](../../logs/c010_native_conditional_score_residual_JSON_20261109_v1/source_certificate.json)核对flow88–160的独立Gaussian桥、Transformer507–546/580–585/748–829的E-only输入、native endpoint与G可见条件，以及原mask/九项。E固定producer给C_t=H_t(X_E,A)，没有X_G value输入；理想独立Z_G在给定A时独立于(B_G,C_t)，虽然B_G与C_t可因数据E而相关。**不是由detach推导统计独立性**，而是桥draw与实际三角value依赖的条件结论；原RNG/flags/BN/FP32仍未认证。

对具有合适regular conditional version的native c，令π_t(db|A,c)为B_G条件law，允许其依t变化。无需假设C可逆或E已经最优。在有限矩与积分求导条件下，

p_t(x|A,c)=∫φ_(t²I)(x−ℓb) π_t(db|A,c)。

正t的Gaussian卷积在x上平滑且正，即使clean prior退化也成立；不据此给native条件支持以外任意c补密度。score是**归一化自由G坐标**的条件score，不是完整192维joint score或物理角度/Cartesian score。

## 2. 正确身份与末stage残差的区别

固定t/A/c对x求导，

s_G=∇_x logp_t=−[x−ℓE(B_G|x,A,c)]/t²=−E(Z_G|x,A,c)/t。

记f_FM=E[Z_G−B_G|x,A,c]。由线性桥可得

m=E B_G=x−t f_FM，n=E Z_G=x+ℓ f_FM，

所以

**s_G=−[x+(1−t)f_FM]/t，R_t=x+(1−t)f_FM=−t s_G。**

若误用B_t=x+f_FM，则即使field恰为FM最优，也有−B_t/t=s_G−f_FM，不等于score。noise t=1时s_G=−x、field项系数0；clean t=0时Gaussian密度/除法本身未必有定义，不能直接把R_t公式延拓成末stage r₀=x+f(x,0)。

这只是固定时间的条件密度身份，不证明C_t随时间变化下的joint E/G连续性、ODE/SDE正确性或生成质量。

## 3. 固定C偏导与重算C的总导数

原value graph中，固定X_E/A/t而改变free X_G，C不变；G-only条件score的偏导因此有明确含义。若一项比较却同时改变E/context而令c=c(x)，那么

d/dx logp_t(x|A,c(x)) = s_G(x|A,c(x)) + J_c(x)ᵀ ∇_c logp_t(x|A,c(x))，

A随之变动时还有A链项。这不是同一个fixed-C score；x↦p(x|c(x))也一般不是原本规范化的条件密度。

例如p(x|c)=N(κc,v)、外部路径c=ax，fixed-C score代入后为−(1−κa)x/v，而总导数为−(1−κa)²x/v，一般不同。若未来条件本身读取当前G噪声，连Gaussian conditional kernel都可能失效（C=X_G给条件点质量）；这不是当前E-only native路径，也不是AD detach能单独修复的概率问题。

此外，条件C score尚未被证明等于给定完整X_E的joint-state G score；那需要额外信息充分性论证，不能把预测endpoint当成oracle E state。

## 4. 原九项目标的field偏差与正t反例

任意有限field f̂换算为ŝ=−[x+ℓf̂]/t，精确误差身份为

**ŝ−s_G=−(1−t)/t·(f̂−f_FM)。**

偏差可来自有限学习，也可来自原九项最优本身；f_FM只是在相同固定native E producer下定义的数学参考，不是已取得的teacher。低t系数大不表示误差必然发散，需知道field偏差随t的阶和实际输入law。

把v91的原Huber反例扩展到真正0<t<1：无前缀K=0、N=34全有效、audio/person/sem0固定；一个G clean坐标b跨帧静态，P(b=0)=3/4、P(b=1)=1/4，其余G clean0。E clean0、数学E field0，native C=tZ_E不含b；完整X_G保留。

给定t，在Σ_i g_i=Nℓ/2时，b=1与0的Gaussian likelihood ratio为1，后验仍1/4。正密度给出规范条件版本；该点附近的开放区域也保持非零偏差，不只倚赖一个零测点。共同预测端点a的原G相关九项是

A_t E[(a−b)²]+B E[h_.1(a−b)]，A_t=1000/(192t²)，B=100/192，

所有G vel/tail/acc/jerk因预测/目标各自静态而为0，E-only项原样固定。纯FM endpoint m=1/4，严格凸square＋Huber的完整九项最优却是

a*₉=1/4−t²/40，f₉−f_FM=t/40，ŝ₉−s_G=−(1−t)/40。

a*₉始终位于Huber线性区；同一风险的各帧最优共同静态，故不是删掉时间项或仅看局部梯度。后验p接近1/4时更一般有a*₉=p−(t²/20)(1−2p)，偏差存在于开放的正概率区域。此例score偏差低t仍有限，**没有证明必然1/t发散**。

这证明“完美优化原九项”也不保证输出真conditional score；不是实际E9权重或动作质量实验，原Huber权重/192分母未改。

## 5. 哪些几何解释成立，哪些被反例否定

如果held-condition分布确是已知单Gaussian N(μ_t,Σ_t)、Σ_t正定，且field恰为FM均值，则R_t=tΣ_t⁻¹(x−μ_t)。其负方向是固定t的score上升方向，范数却有协方差权重，非一般Euclidean距离或姿态误差。没有取得实际μ/Σ/field calibration，不能据此建质量gate或改采样器。

**满秩clean反例：** B~N(μ,τ²)，native C独立时，精确FM field

f=[(t−ℓτ²)x−tμ]/[t²+ℓ²τ²]

在t=0趋−x，故边界x+f(x,0)对每个x都为0；clean score −(x−μ)/τ²却通常不为0。零boundary residual不能定位高密度样本。

**多模态反例，完整34帧保留：** clean b=±a等概率，在选定G坐标跨帧相同，E clean0/field0令C无信息；其它G维度仍是独立pure bridge noise并被条件化。选定g向量的正t密度为

p(g)=½N(g;m1_N,t²I)+½N(g;−m1_N,t²I)，m=ℓa，

s(g)=−g/t²+(m/t²)1_N tanh(mΣ_i g_i/t²)。

g=0且其余clean-zero G坐标的观测也为0时，整个自由G score和精确R_t均0。log密度Hessian为−I/t²+(m²/t⁴)11ᵀ；若Nm²>t²，mode轴曲率为正，原点是该轴上的密度低谷、全向量空间的鞍点，而不是mode。**零精确score residual也不是几何接近或好动作证明。** 这是数学静态law，不重复不可约误差分解，也不宣称实际人体数据有此形状。

v92使用的是t=0、有限原九项field的r₀，并沿正α推移返回窗；它不是正t的R_t，更不是已标定score。连正t符号R_t=−t s的类比都不能认证逆时间轨迹质量；当前sampler仍是原RK4 ODE，没有接SDE或score模块。

## 6. 全部代价与保留边界

| 项目 | 本轮结果/未知 |
|---|---|
| 减少的不确定性 | 正t numerator、fixed-C导数、原九项偏差与零残差几何限制全部明确 |
| 潜在收益 | 得到可检验的数学校准参考及充分条件，尚未取得实际teacher/score/metric |
| 退化风险 | 错numerator、重算条件或auxiliary field偏差会破坏score解释；不能由残差范数推联合质量 |
| 姿态/幅度/表情 | NOT_MEASURED；人工正t law不是动作实验 |
| 自然度/协调 | NOT_MEASURED / NOT_ESTABLISHED |
| 原九项 | 原FM1000、G vel1000/tail250/acc500/jerk100、E vel1000/acc500/jerk100、Huber100及192分母/mask/sem保持 |
| 调用/时间 | 模型/数组/权重/forward/AD/更新/远端0；研究计算/实验准备/LAN传输0秒；本机source/手工/文档协调非零，整轮墙钟未全程计时 |
| 未来完整成本 | 所有参数/状态/BN/EMA/RNG/flags、E/G/shared/private-audio调用、内存/FLOPs/IO/latency、准备/双向传输及全部质量仍须核算 |

实际f̂−f_FM/score校准、C是否保留full X_E信息仍UNKNOWN；v92的实际terminal r、numeric h及质量变化未知继续保留。I/AT各755更新、v5回退1115/1039/1268、六比较17340代价/30核心/全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原neural最终RNG/flags、IO11/observer UNKNOWN，旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED；v79实际Python/helper退出与quota UNKNOWN；v83准备超限及static helper身份/RSS/IO未知保持。482条前继绑定含重复逐字节核验，不改旧数据/权重/SHA/STOP/claim/null/未知计数或用户改动。

判决：**NATIVE_CONDITIONAL_SCORE_IDENTITY_VALID_WITH_EXACT_FM_FIELD_FULL9_PROXY_NOT_CERTIFIED**。无sampler/teacher/new loss/实现/训练/预算或默认改动，不重开v79/v83，不永久禁训。

## 唯一下一步

**ONE_NATIVE_E_ENDPOINT_INFORMATION_EQUIVALENCE_REVIEW**：一次固定正t的冻结源/手工信息充分性审查，判断native C_t=X_E−tF_E是否在G条件score/目标law意义下等价于完整X_E；区分可测充分性与更强全局injectivity，给正条件/例和别名反例，保留完整X_G/A。不重复v75局部Jacobian/rollout传播、v85扰动nuisance或本score求导，区分理想marginal-FM producer与原九项/有限field、以及信息保留和数值稳定；不假定非线性协方差秩保持、不重开旧输入探针/准备，无载荷/模型/AD/数值模拟/远端/实现/训练/预算。

证据：[final_state](../../logs/c010_native_conditional_score_residual_JSON_20261109_v1/final_state.json)、[score_identity](../../logs/c010_native_conditional_score_residual_JSON_20261109_v1/fixed_native_condition_score_identity.json)、[derivative_scope](../../logs/c010_native_conditional_score_residual_JSON_20261109_v1/held_vs_recomputed_condition.json)、[full9_bias](../../logs/c010_native_conditional_score_residual_JSON_20261109_v1/full9_field_score_bias.json)、[geometry_scope](../../logs/c010_native_conditional_score_residual_JSON_20261109_v1/residual_geometry_scope.json)、[quality_cost](../../logs/c010_native_conditional_score_residual_JSON_20261109_v1/quality_cost_and_boundaries.json)、[next](../../logs/c010_native_conditional_score_residual_JSON_20261109_v1/next_single_unit.json)。
