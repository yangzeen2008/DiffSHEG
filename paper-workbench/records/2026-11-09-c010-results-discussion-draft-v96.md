# C-010 结果与讨论 v96：量化 E 别名的正概率与原九项风险

2026-11-09。完成 ONE_QUANTIZED_E_ALIAS_ORIGINAL9_TARGET_RISK_REVIEW，接续 [v95](2026-11-09-c010-results-discussion-draft-v95.md)。[证据入口](../../logs/c010_quantized_E_alias_original9_target_risk_JSON_20261109_v1/final_state.json)、[来源绑定](../../logs/c010_quantized_E_alias_original9_target_risk_JSON_20261109_v1/input_bindings.json)、[源码范围](../../logs/c010_quantized_E_alias_original9_target_risk_JSON_20261109_v1/source_certificate.json)。仅冻结源码与手工概率/凸风险证明，无模型、数值积分、模拟、AD、数组或远端。

## 本轮结论与减少的不确定性

**v95 的数值别名可以嵌入正概率、保留完整 G 且原九项风险严格变坏的参考 law；但正概率别名也可以对目标完全无害。** 差别是给定 G/A 后被合并的 E 状态是否带来不同的目标最优动作。证明直接处理非 Gaussian 的 E-bin 后验与原 FM+Huber，不用 FM 均值偷换九项最优。严格正不等于效应显著，也未认证实际 E9 碰撞、幅度、抖动或协调。

## 1. 明确参考观察通道，补上零测集缺口

取 source 合法 K=0、N=34、t=ell=1/2，固定音频/person/A、sem=0。b~N(6/7,1/7)，一个 G clean 坐标全部帧均为 b，其余 G clean0；一个 E 帧/坐标 clean b，其他 E clean0；全部桥噪声独立。保留所有 g_i=ell b+t Z_Gi，而选定 real E bridge e=ell b+t Z_E 经过明确的量化通道。

指定 binary precision p≥3、u=2^-p、指数范围充分，有限集合 S 为[1/2,3/2]中的 p-floats。Q(e) 取最近 S 值、ties-even、两端饱和；Gaussian 下 ties 零概率。此饱和仅让未界定的 Gaussian tails 有有限观察 law，**不是源码中的 clamp，不是默认推理改动，也不声称复现真实全 tensor IEEE 桥**。其他 E 观测仅含独立噪声。

两个相邻输入原子 q1=1、q2=1+2u 的开 cell 分别

    I1=(1-u/2,1+u), I2=(1+u,1+3u).

固定参考 producer H(q)=3/4+q/4、f(q)=2(q-H(q))，交付 RN_p(f(q)) 后做 t1/2 乘减舍入。q 范围有界，指数范围充分时所有 field/操作有限。在 q1/q2 处 field0/3u、乘积0/3u/2都精确，按 v95 最终舍入 C(q1)=C(q2)=1。

比较 FULL_Q 观察者(g,Q,A)与 compressed 观察者(g,C(Q),A)，隔离**已量化输入到 endpoint 条件的额外信息损失**，不是 full-real-E→Q 风险或实际精度试验。E producer/output 与原目标保持，信息观察者是无限制函数族，不是实际共享 Transformer 训练。

## 2. 完整 G 后验与有序的非 Gaussian bin law

令 mu_b=6/7、tau²=1/7。所有 G 观测给

    v=(tau^-2+N ell²/t²)^-1>0,
    m=v(mu_b/tau²+ell sum_i(g_i)/t²),
    e|g~N(ell m,qv), qv=t²+ell²v>0,
    b=m+k(e-ell m)+epsilon,
    k=ell v/qv>0, epsilon~N(0,w), w=v t²/qv>0.

给定 g，epsilon 与 e 独立。对每个有限 g，e|g 的密度在 I1/I2 上严格正，所以 pi_j(g)=P(Q=q_j|g)>0，且 pi_C(g)=P(C=1|g)≥pi1+pi2>0。现在是 Q 的正概率事件，而非连续 law 下两个孤立实数。

Q=q_j 后，e 是截断 Gaussian，b 是其 affine image 加独立 Gaussian；它一般非 Gaussian、非对称。分别从两个 cell 后验抽 e1/e2，有 e2>e1 a.s.，给两者加同一个 epsilon 后得到 b2>b1 a.s.。因此 E b2>E b1；任意 a，clip((a-b2)/delta,-1,1) 的期望不大于第一 cell。此耦合是手工概率论证，未抽样。完整 G 的有限 N、正t 仍留下 k,w>0，不能补回该目标信息。

## 3. 原 FM+semantic Huber 的最优动作严格不同

一个选定 G endpoint a 在所有 N 帧共享时，其 G 点态原风险为

    r_j(a|g)=A_t E[(a-b)²|g,Q=j]+B E[rho_delta(a-b)|g,Q=j],
    A_t=1000/(192 t²), B=100/192, delta=0.1,
    rho_delta(r)=delta SmoothL1(r/delta).

192 分母与 N 帧平均保持。其导数

    r_j'(a)=2A_t(a-E[b|g,Q=j])
             +B E[clip((a-b)/delta,-1,1)|g,Q=j].

FM quadratic 令风险强凸且 coercive，存在唯一最优 a_j*；一般不是 posterior mean。|a_j*-E[b|g,Q=j]|≤B/(2A_t) 亦保证平方矩可控。由有序耦合，第二 cell 的 FM 导数严格更小，Huber 导数不更大，故对每个 a 都有 r_2'(a)<r_1'(a)，从而 **a_2*(g)>a_1*(g)**。没有假设量化 bin 的 Huber optimum 仍在 Gaussian center。

## 4. 原全部九项闭合：严格正风险差

FULL_Q 观察者把选定 G endpoint 每帧设 a_Q*、其他 G 坐标0；预测与目标 G 都是静态序列，原 SO(3) velocity/tail/acceleration/jerk 四项全0。任何非恒定动作的这些损失都非负；每帧 pointwise target law 又相同，故非恒定动作不可能再降低原最优风险。

compressed 观察者也使用自身 mixture 后验的 FM+Huber 最优 a_C*，不是 mixture mean；同一 a_C* 可使每帧 pointwise 风险最小且 G 时间项0。E-only FM、Huber、velocity/acceleration/jerk 都作为固定 producer/output 的原目标保留，两个观察者的总体期望相同，不假定它们0，也不删掉。

强凸性给每帧相对 FULL_Q 最优的超额至少 A_t/N·(a_i-a_Q*)²。对任意 compressed 可测动作，条件方差给

    Delta R_9 ≥ A_t E Var(a_Q*|G,C,A) >0.

单看 C=1 的两 cell，方差配对展开还给明确的正项

    Delta R_9 ≥ A_t E_G[pi1 pi2/pi_C · (a_2*-a_1*)²] >0.

其他别名 cell 不会抵消该非负方差。所有最优风险有限：Gaussian target 有有限矩，选定 E 输入/producer 有界，其他 E 高斯矩有限，|a*-conditional mean|≤B/(2A_t) 加 Jensen 控制动作平方矩。结论针对固定正t参考通道；不声称此正下界有实际可观大小、能被有限 receiver 达到或已对应动作退化。

## 5. 无害反例：正概率碰撞仍可零目标风险差

让 E 的 latent b_E 与 G 的 b_G 独立、各自同一 Gaussian prior，保留同一 Q/C 数值别名，G b_G 仍跨 N 帧恒定，A/sem固定。给定完整 G/A，所有 G 目标与权重独立于 Q/C，因此 p(b_G|G,Q,A)=p(b_G|G,C,A)=p(b_G|G,A)。G 原九项最优动作/风险完全相同，E-only 总体项也保持，故 Delta R_9=0；碰撞仍有正概率。

因此数值碰撞、事件概率、目标相关性、效应大小、真实动作变化是不同门槛。此例不声称实际 E 与 G 独立，只否定“所有数值别名必然损害动作/原目标”的普遍推断。

## 6. 收益、退化、成本与未测边界

本轮减少的是 v95 两点反例的零测集与原九项最优性不确定性：正概率相关别名可严格损害原风险，无关别名可零损失。它不是实际因果归因，也不准入 clipping、raw-E bypass、精度/FMA更改、额外loss或训练。量化观察 law 是显式假说，不能冒充源码运行记录。

原九项保持 FM1000，G velocity1000/tail250/acceleration500/jerk100，E velocity1000/acceleration500/jerk100，semantic Huber100；192分母/mask/known U/SO(3)与原50步RK4不改。I/AT各755更新、v5退化1115/1039/1268、六比较17340 costs/30 cores全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false 保持。姿态/幅度/表情/自然度NOT_MEASURED、协调NOT_ESTABLISHED、实际E9响应UNKNOWN。

原 neural 最终 RNG/flags、IO11/observer、旧32MiB/180s及helper身份、v79真实Python/helper退出和资源、v83超时STOP/身份/RSS/IO、v92末stage r/h/组装质量、v93 score校准、v94信息充分性/恢复稳定性、v95 dtype/fusion/FTZ/真实数值别名全部未知保持。新参考通道的正概率证明不能清除实际E9未知计数。v79/v83不补plan/patch/重试/v2/regrant，无准备队列。

535条历史绑定与17条当前来源逐字节SHA核验，重复行保留，无封存载荷读取。模型/数组/前向/AD/数值积分/模拟/更新/远端均0；研究计算、实验准备、LAN传输各0秒。本地冻结源/手工证明/文档哈希工作非零，整轮墙钟未完整计量，未激活旧余额或新预算。未来仍须完整姿态/幅度/表情/自然度/协调及参数/调用/BN/RNG/EMA、RSS/显存/FLOPs/IO/时延、准备/传输代价；元数据验证通过不是动作质量证据。

## 唯一下一

**ONE_QUANTIZED_E_ALIAS_RISK_MATERIALITY_BOUND_REVIEW**：一次冻结源/手工风险尺度审查，检验严格正是否推出不可忽略的损失，明确 interior cell 与饱和 tail 的差异，给小效应族或所缺条件；不把局部窄 cell 估计当全局 tail 界，也不以 FM 均值替代九项最优。实际 E9 不测，禁止模型/数组/AD/数值积分/模拟/远端/实现/训练/新预算，不续旧准备。
