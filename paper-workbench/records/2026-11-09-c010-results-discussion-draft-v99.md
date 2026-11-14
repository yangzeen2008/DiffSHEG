# C-010 结果与讨论 v99：无偏舍入的时间相关性与原九项两向反例

2026-11-09。完成 ONE_SHARED_ROUNDING_DRAW_TEMPORAL_CORRELATION_REVIEW，接续[v98](2026-11-09-c010-results-discussion-draft-v98.md)。[入口](../../logs/c010_shared_rounding_temporal_correlation_JSON_20261109_v1/final_state.json)、[绑定](../../logs/c010_shared_rounding_temporal_correlation_JSON_20261109_v1/input_bindings.json)、[源码范围](../../logs/c010_shared_rounding_temporal_correlation_JSON_20261109_v1/source_certificate.json)。只读冻结源/手工joint-law证明，无模型、数组、AD、随机draw、数值模拟或远端。

## 结论与减少的不确定性

**相同逐帧无偏边缘不决定时间或原九项收益。** 共享uniform可以把同cell误差变成共同姿态偏移而降低时间项；同一个源匹配构造换成两帧非精确模式，则共享draw严格增加原九项。固定输入无偏也不认证跨adaptive调用复用随机数仍无偏。此处补齐joint-law、损失位置与RNG假设，不识别实际E9误差或准入任何舍入/相关噪声修法。

## 1. 固定输入的协方差，不只看均值/方差

固定c_j的邻值L_j/U_j，d_j=U_j-L_j，theta_j=(c_j-L_j)/d_j，理想mode1误差

    epsilon_j=d_j(1{V_j<theta_j}-theta_j).

独立和共享uniform都有E epsilon_j=0、variance=d_j²theta_j(1-theta_j)。独立draw的非对角covariance0；同一个fresh V给

    Cov(epsilon_i,epsilon_j)=d_i d_j[min(theta_i,theta_j)-theta_i theta_j].

对固定D/W，期望时间平方项是trace(DᵀWD Sigma)。相同diagonal不固定这个值。若全部d/theta相同，令sigma²=d²theta(1-theta)，独立误差的每个一/二/三阶有效差分MSE为2/6/20倍sigma²，共享误差全为0。这里先是系数误差的线性结论，不能直接冒充真实G旋转或E输出损失。

## 2. 条件误差、E输出误差与SO(3)路径明确分开

源码先算E场再用X_E-tF_E重构条件，最后把条件交G；**仅在E→G条件处做舍入，不会直接改E返回场、E端点或三项E时间损失**。表情source的原coefficient差分公式只能在另有输出响应假设时使用，不能把条件变化直接记到E质量。

为完整原九项给一个源形式参考：固定t_star=1/2、N34、合法K0字典、全部帧有效、音频/person/sem0。预定E clean pattern c_j，有限场(e_j-c_j)/t_star在本t精确重构它；其他E场/目标可取固定精确值。只舍入交G的C，E自身输出保持。没有按case偷读自由GT；c_j是预定position pattern。

G clean物理旋转全为identity，normalized a0抵消源码mean。选一有正权重w*的arm joint/axis，原std为s_axis>0，参考receiver归一化端点为a_j=a0+gamma epsilon_j，其余坐标精确baseline；本t场为(g_j-a_j)/t_star。记beta=s_axis gamma，要求0<|beta|d<pi，使SO(3) relative-log严格等于beta D epsilon的单轴向量；source acceleration/jerk精确为beta D²/D³ epsilon，无小角近似或wrap。

在任意固定input pattern，逐帧边缘一致使原G FM及semantic Huber期望一致；E FM/Huber/三时间项保持。设K_w=w*/(3 sum_joint_weights)>0。source显式K0字典的has_prefix=false，所以有效帧归约均匀；原topk tail fraction0.1保持。原body/arm权重、axis-angle反归一化与mask均不删除。

## 3. 同cell正例：时间损失下降但共同姿态偏移更重

全部N个c_j=L+theta d、theta∈(0,1)。共享draw使每帧epsilon相同，四项G temporal/tail全0；独立draw有正的一/二/三阶期望与正概率tail，故此参考中共享的期望原九项严格低于独立（pointwise与E项相同）。

代价是误差整窗持续：时间均值signed-angle误差variance，共享为beta²sigma²，独立为beta²sigma²/N。低jerk可来自共同随机姿态偏移。此参考下RN也有共同偏移和0时间项，其逐点误差反而通常更小；共享相对独立SR的收益不认证优于native RN。实际幅度/自然度/协调和全部真实质量未测。

## 4. 两非精确帧反例：共享draw严格增加完整九项

仍N34，仅frame0和2的c_j=L+theta d，其余32个条件值为可精确表示L。两种策略逐帧边缘完全相同，只有epsilon0/epsilon2非零；共享时两者相等。准确差分序列为

    D epsilon=(-epsilon0,epsilon2,-epsilon2,0,...),
    D² epsilon=(epsilon0+epsilon2,-2epsilon2,epsilon2,0,...),
    D³ epsilon=(-epsilon0-3epsilon2,3epsilon2,-epsilon2,0,...).

期望平方和：velocity两者3sigma²；acceleration独立7、共享9倍sigma²；jerk独立20、共享26倍sigma²。其余选定arm速度错误至多3个非零。原tail在33有效帧、至少1个arm、fraction0.1时k=ceil(33*n_arm*0.1)≥4，故topk完整包含这3个非零及零值，期望tail相同，不用covariance近似topk。

保持FM、Huber、E全部项和velocity/tail不变，原500/100权重给

    E L9(shared)-E L9(independent)
      =K_w beta²sigma²[500*2/(34-2)+100*6/(34-3)] >0.

这是同边缘/保留完整原九项的严格退化例；不是实际E9 gain/std/失败率测量，也没有证明实际Transformer实现此参考field。共享随机数不普遍减少jerk，更不普遍改善动作。

## 5. 固定边缘无偏与adaptive条件均值不同

两个相同固定threshold共享V时epsilon2=epsilon1，故E[epsilon2|epsilon1]=epsilon1≠0。原scalar序列的mean-independence不能照搬。更强的手工adaptive例：B1=1{V<1/2}；若B1=1则theta2=3/4，否则theta2=1/2；复用同V算B2。前半区间epsilon2=d/4，后半区间epsilon2=-d/2，合计E epsilon2=-d/8。固定theta的新鲜mode1规则无偏，不代表这个复用程序无偏。

也不能反向说一切共享都不合法：若每stage/call用一个全新shared uniform，且独立于该stage过去，当前input给定past后固定，则本stage向量条件均值仍0；但这不是scalar内序列mean-independent，也不同于同draw跨adaptive stages复用。需另建block论证，不能直接套旧定理。这里没有对实际RK4/RNG作任何认证。

官方randfunc接口允许相关vector，本身不保证这些假设。共享分组、per-stage reset、shape/mask、normal/subnormal顺序、persistent options与RNG序列化/恢复都影响状态。广播一个draw仍需N次比较/写入，不自动省计算/内存。跨通道共享还会引入相关性，但相关性不等于语义协调。

## 6. 质量、代价与旧边界

本轮把固定边缘、时间joint-law、SO(3)响应、损失位置与adaptive状态分开。没有新实际E9证据，不准入SR、共享RNG、有色先验或旧路线；匹配AR1已完成负结果不重开，不扫rho/sigma。低jerk/loss不宣称联合改善。

原FM1000，G velocity1000/tail250/acceleration500/jerk100，E velocity1000/acceleration500/jerk100，semantic Huber100；192分母/mask/known U/SO(3)、原50步RK4保持。I/AT各755、v5退化1115/1039/1268、六比较17340 costs/30 cores全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false。姿态/幅度/表情/自然度NOT_MEASURED、协调NOT_ESTABLISHED、actualE9responseUNKNOWN。

原neural最终RNG/flags、IO11/observer、旧32MiB/180s与helper身份、v79真实Python/helper退出/资源、v83超时STOP/身份/RSS/IO、v92末stage r/h/组装质量、v93score校准、v94信息充分性/稳定性、v95dtype/fusion/FTZ/别名、v96相关事件/大小、v97实际数值份额、v98actualSR效果/状态成本均保持未知；参考反例不减少实际未知计数。v79/v83不补plan/patch/重试/v2/regrant，无准备队列。

604条历史绑定、24条本轮来源逐字节SHA核验，重复行保留，无封存输出读取。模型/数组/量化器/随机draw/AD/模拟/更新/远端均0；研究计算/实验准备/LAN传输各0秒。本地冻结源/手工证明/文档哈希非零，整轮墙钟未完整计量，未激活旧余额/新预算。未来仍需原九项/全部物理质量以及参数/调用/BN/RNG/EMA、RSS/显存/FLOPs/IO/时延/准备/传输成本；CPU文档通过不算动作证据。

## 唯一下一

**ONE_NATIVE_CONDITION_CAUSAL_EVIDENCE_PRIORITY_SYNTHESIS**：一次整合v94–v99的统计充分性、数值别名/效应大小和RNG时间joint-law，与已合法汇总的I/AT/v5证据形成竞争机制/直接证据/缺口/具体falsifier表，只选一个非重复下一工作单元，避免继续无优先级扩展数值支线。不重算旧指标、不读封存输出，不重开AR1/弱核/三角/BN/prefix或旧准备，无模型/数组/AD/模拟/远端/实现/训练/新预算。
