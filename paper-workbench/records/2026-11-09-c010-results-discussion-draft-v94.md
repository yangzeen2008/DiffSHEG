# C-010 结果与讨论 v94：native E endpoint 的信息充分性

2026-11-09。完成 ONE_NATIVE_E_ENDPOINT_INFORMATION_EQUIVALENCE_REVIEW，接续 [v93](2026-11-09-c010-results-discussion-draft-v93.md) 的唯一下一。证据：[入口](../../logs/c010_native_E_endpoint_information_equivalence_JSON_20261109_v1/final_state.json)、[来源绑定](../../logs/c010_native_E_endpoint_information_equivalence_JSON_20261109_v1/input_bindings.json)、[冻结源证书](../../logs/c010_native_E_endpoint_information_equivalence_JSON_20261109_v1/source_certificate.json)。只读冻结源码与手工推导，未执行模型、数组、AD、数值模拟、远端或新预算。

## 本轮结论与减少的不确定性

**“把 noisy E 预测成 endpoint 就必然丢失 G 信息”不成立；“C 与 E 同维所以信息等价”也不成立。** 理想纯 FM 的 E posterior mean 在明确满仿射支撑条件下可全局单射，保留相关信息；一般有限场可把正负 E 折成同一个 C，哪怕保留完整 G，原九项 Bayes 风险仍严格变差。实际 E9 是否发生这种折叠仍未知。这里补齐的是 v93 conditional-C score 升格为 joint-state G score 所缺的统计条件，不是动作改善或实际根因结论。

## 1. 条件目标充分性比全状态可逆更弱

固定 0<t<1、ell=1-t。E 是完整 X_E,t（含 noisy known prefix），G 是实际完整 X_G,t；A 保留实际 G 可见的原始音频/私有 HuBERT 原输入、有效 person、位置/长度/mask、provided U 等。固定 producer 参数/状态与上下文，C=H_t(E,A)=K U_E+P(E-t F_E)。不凭空给 G 加 free GT、Z_E 或不可见 producer 随机数；若后者变化，需另处理随机条件通道。源 transformer795–809 明确先计算 endpoint，再恢复 known U；E encoder 本身仍看 noisy known E。

令 Y_G 包括 free clean G 及 G 原目标所需的隐藏 semantic 等变量。充分条件为

    Y_G independent of E | (G,C,A).

此条件让任意 G 动作的原目标条件风险相同。可测恢复 E=T(C,A) 是更强的充分条件，非必要条件。仅对纯 FM/score，posterior mean equality E[B_G|G,E,A]=E[B_G|G,C,A] 已足够；但不认证 nonlinear Huber/完整九项的 target law。

在 v93 理想桥的独立性/光滑条件下，tower property 给

    f_C*=E[f_E* | G,C,A]; s_C=E[s_E | G,C,A],
    s_E=gradient_G log p(G,E|A)=gradient_G log p(G|E,A).

所以 conditional-C score 一般是别名 E 状态上 joint G score 的平均，不是每个 E 的 joint G score。未重复求 v93 的 score 微分。纯 FM 最优风险差为 E||f_E*-f_C*||²≥0；一般原九项也有“完整 E 观察者可模拟 C 观察者”的 Bayes 信息单调性，但不能推广到有限共享网络/优化实际收益。

known 恢复不能单独证明整个 C 映射丢信息，自由 C 也可能编码 known noise。相反，在理想 marginal FM E 最优下，给定 provided U/A，known E Gaussian noise 与 free target/G 独立，理想 free C 忽略这部分 noise。此时完整 map 不可逆，却可在 free map 可逆时对 G 目标充分；实际 E9 不获此认证。

## 2. 正例：理想 marginal FM posterior mean 可单射

仅在理想 marginal **纯 FM E** 下，free bridge e=ell B_E+t Z_E 的 endpoint

    C*(e)=e-t F_E*(e)=m_t(e)=E[B_E|e,A],
    D_e m_t(e)=(ell/t²) Cov(B_E|e,A).

假设 conditional prior 有有限矩、满仿射支撑且后验可微。正 Gaussian likelihood 保持支撑的仿射包，故 posterior covariance 正定。任意 d=e1-e2≠0，沿连线积分得到 dᵀ[m_t(e1)-m_t(e2)]>0，故全局单射到其像。光滑正定导数给局部逆并在像上拼接为可测恢复；不声称满射到 R^d、统一逆 Lipschitz 界或实际解码稳定性。非线性协方差 rank 不作一般不变断言；满仿射支撑也不是流形内在维数。

标量 Gaussian B_E|A~N(mu,tau_E²)，tau_E>0 时，q_E=ell² tau_E²+t²，kappa=ell tau_E²/q_E>0，

    C*(e)=mu+kappa(e-ell mu).

任意固定正 t<1 可逆，任意 E/G 相关信息都保留。t→1 时绝对逆增益 1/kappa 发散，而标量条件数仍可为1；恰好 t=1 时 C*=mu 常量。这区分 exact-real 信息和稳定恢复。原九项有限共享学习的实际 F_E 不等同这个理想 marginal FM producer，不能拿此正例证明 E9 可逆。

## 3. 反例：保留完整 G，正负折叠仍损害完整九项

采用 source 合法 K=0 分支，N=34。b~N(0,tau²)，tau>0；一个 G 坐标的 clean 值在全部 N 帧均为 b，其余 G clean0；一个 E 帧/坐标 clean b，其余 E clean0。音频/person 固定、sem=0，全部桥噪声独立；全部 G 观测保留。固定 t_star∈(0,1)，令选定 E 场为 (e-e²)/t_star（分母是固定系数，不是运行时间 s），其他 E 场0。其时间延拓有限连续；在 t=t_star 条件 C=e²。它是抽象有限场，不声称已找到对应 Transformer 权重或实际 E9 折叠。

完整 G 后验为

    v_g=(tau^-2+N ell²/t²)^-1; m_g=v_g ell sum_i(g_i)/t²,
    mu=ell m_g; q=t²+ell² v_g; k=ell v_g/q>0,
    e|g~N(mu,q); m_E=E[b|g,e]=m_g+k(e-mu).

对 c=e²>0，正负 sqrt(c) 均有正后验概率；w_plus=sigmoid(2 mu sqrt(c)/q)。因而

    E[e|g,c]=sqrt(c) tanh(mu sqrt(c)/q),
    Var(e|g,c)=c sech²(mu sqrt(c)/q)>0.

两个完整 E 的目标均值差2k sqrt(c)，所以 target-law/score 信息等价失败发生在正概率集合，不依赖 g=0 的零测特例。其他 E/C 坐标只是独立 noise，不能补回符号。原加权 FM 信息损失为

    [1000/(192 t²)] E[k² Var(e|g,C)] >0.

N 帧平均抵消 N 因子，分母保持192。完整 E 下 b 后验 Gaussian 中心为 m_E；原 FM endpoint quadratic 与 sem0、scale0.1 的对称凸 Huber 均在 m_E 最小。把 G endpoint 每帧设 m_E，其余坐标0，预测和目标都为静态序列，G angular velocity/tail/acceleration/jerk 四项均0。原全部非负时间项不能抵消 FM 的风险差。

对任何 C 可测动作 a_i，其每帧条件 FM+Huber 相对 full-E 最优的超额至少1000/(192 N t²)·(a_i-m_E)²。Huber 在 full-E 对称后验下也被 m_E 最小化，故不能给负补偿。条件方差给 E(a_i-m_E)²≥E Var(m_E|g,C)=E[k²Var(e|g,C)]，汇总得到完整九项的同一严格正下界。compressed 后验是混合 Gaussian，其 FM+Huber 最优 a_C **不必是 posterior mean**；但各帧同一 a_C 可同时最小化逐帧项且时间项0，无需偷换九项最优。

E producer 保持固定，E-only FM、Huber 与三项时间损失均保留，两个 G 信息观察者的总体期望完全相同，不能抵消 G 超额；固定正 t 下 Gaussian 多项式矩保证此构造有限。该结果只是静态 reference law 的 Bayes 信息差，不估计实际数据的退化量、自然度或协调。

## 4. 收益、退化、成本及未知边界

收益是排除两个互反的自动推论：endpoint 预测不必然造成相关信息瓶颈，同维 C 也不自动保留相关信息。支持把“信息丢失”作为需要直接证据的可证伪机制。退化反例表明完整 G 与其 noise 状态不能一般补回 E 折叠；正例又表明 exact-real sufficiency 不给数值稳定性、容量/优化或动作保障。未建议 raw-E bypass、逆解码器、新 loss、score/SDE sampler 或重训。

原九项保持：FM1000，G velocity1000/tail250/acceleration500/jerk100，E velocity1000/acceleration500/jerk100，semantic Huber100；192分母、mask、provided U、SO(3) 时间路径和原50步RK4均未修改。未来任何实际方案仍须同时计姿态、幅度、表情、自然度、协调及参数/调用/BN/RNG/EMA、显存/RSS/FLOPs/IO/时延、准备与传输代价。

I/AT各755更新、v5三项退化1115/1039/1268、六比较17340 costs/30 cores全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false 保持。姿态/幅度/表情/自然度NOT_MEASURED、协调NOT_ESTABLISHED、实际E9响应UNKNOWN；原neural最终RNG/flags、IO11/observer、旧32MiB/180s与helper身份未知、v79真实Python/helper退出与资源未知、v83超时STOP/身份/RSS/IO未知、v92末stage实际r/h/组装质量未知及v93 score校准/C信息未知均保留，不以解析条件解除未知计数。v79/v83不补plan、不改代码、不重试/v2/regrant，无准备队列。

499条历史绑定逐字节SHA核验保留（重复行不去重）；本轮新增来源绑定18条。零模型/载荷/前向/AD/更新/远端/数值模拟，研究计算/实验准备/LAN传输各0秒；本地源读取、手工证明、文档与哈希非零，整轮墙钟未完整计量。未激活任何旧余额/新预算。代码/CPU文档通路通过不属于动作质量证据。

## 唯一下一

**ONE_NATIVE_ENDPOINT_REAL_INFORMATION_VERSUS_FINITE_PRECISION_SCREEN**：只做一次冻结源/手工数值稳定性筛查，比较 exact-real 单射与 native e-t F_E 重构/舍入、绝对逆增益与条件数，给显式误差界和保信息正例。小 gain 本身未必丢 bit（例如无偏移、无 underflow 的幂二缩放）；也不能用纯实数可逆认证实际浮点充分性。实际 dtype/collision/RNG/flags 不测不填。禁止模型/数组/FP32测试/模拟/AD/远端/新预算，不重做 v75 传播/v77 residual law 或旧输入探针，不恢复旧准备。
