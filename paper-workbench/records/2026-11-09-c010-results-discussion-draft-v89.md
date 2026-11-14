# C-010 结果与讨论 v89：有限连续场与干净端点Bayes风险的差距

2026-11-09。承接[v88](2026-11-09-c010-results-discussion-draft-v88.md)唯一单元。冻结源与手工概率/极限分析；没有模型/数组/权重、AD、数值积分/符号程序/模拟、远端或新预算。

## 结论与减少的不确定性

**静态退化桥law中，固定连续接收器在t→0确有逐t场风险差距，但端点误差仍趋0，近端点总体超额风险有限且随区间宽度线性缩小。** 这不是实际E9失败或抖动/幅度失配解释；另给满秩干净Gaussian law反例，说明这一FM连续性障碍并不普遍。

Bayes规则沿数据抽样路径二阶矩有界，却不一定能在干净对角支撑上联合连续延拓。固定有限场不能借连续输入恢复被t压缩到0的噪声方向；但越来越陡的连续函数序列仍可让整体原九项风险逼近Bayes下界，不能把“每个固定场有局部差距”改称全局不可约正下界。

## 1. 源范围、可见信息和收敛假设

沿用静态桥引理：N=34，M=N+1，K=0无前缀合法分支，b~N(0,τ²)、τ>0；G一个坐标跨帧干净值b，其余G干净坐标0；E一个信号坐标干净b，其余0，数学producer F_E=0。g_i=(1−t)b+tZ_i，native c=(1−t)b+tZ_E，各Z独立。**本轮仅native s=0，没有额外噪声。** 真实可见audio/H/person/sem固定，完整raw X_G、全部C/位置/mask均保留；不暴露自由GT或Z。

这是source允许的无前缀人工退化law，**不是known20、实际BEAT/E9或人体动作law**。当t→0，所有raw输入趋于同一干净D(b)：选定G坐标各帧b、E信号b、其它干净0。其它G/E维度也有tZ并一起趋0，不能把它们偷偷替成可见Z或除以t后当原输入。

假设同一个固定f在这些D(b)上联合连续；模式/有效normalization状态固定，外部随机性若保留须独立于当前Z并条件化。还需L²收敛f_i(U_t,t)→F_i(b)，一个充分条件是小t下|f_i(U_t,t)|≤H且E H²<∞，配合Gaussian target矩。**只有逐点连续性不够交换期望。**

[source_certificate](../../logs/c010_finite_field_clean_endpoint_continuity_gap_JSON_20261109_v1/source_certificate.json)核对flow88–160的原uniform t/直接field；Transformer44–59有界sin/cos时间输入、74–99 stylization、507–603的raw条件/最终field、795–809 native endpoint。有限权重、正eps/固定有效统计与模式下，这些操作容许连续性及Gaussian多项式包络；没有测量E9增益常数或实际BN/RNG/FP32行为，原neural最终flags仍UNKNOWN。

## 2. 固定连续场的极限与Bayes路径极限

令选定G坐标、34帧平均的场风险

R_f(t)=(1/N)Σ_i E[(f_i(U_t,t)−(Z_i−b))²]。

L²收敛后，Z_i独立于F_i(b)、均值0方差1，因此

R_f(t) → 1+B_f，B_f=(1/N)Σ_i E[(F_i(b)+b)²]≥0。

最好的这个极限为1，需F_i(b)=−b；**未声称实际Transformer可精确表示此函数**。

另一方面，完整g和c下的Gaussian后验是

m_t=τ²(1−t)(Σ_i g_i+c)/[t²+Mτ²(1−t)²]，

v_t=τ²t²/[t²+Mτ²(1−t)²]。

Bayes field f*_i=(g_i−m_t)/t（t>0），其风险

R_*(t)=v_t/t²=τ²/[t²+Mτ²(1−t)²] → 1/M。

令S_Z=Σ_j Z_j+Z_E。代入同一随机路径可见(m_t−b)/t→S_Z/M，故

f*_i(U_t,t) → Z_i−b−S_Z/M。

不同噪声路径趋向同一raw输入D(b)，却得到不同field极限，所以f*不能在那里联合连续延拓。**沿分布二阶矩有限与raw输入上的联合连续不是同一条件**，这没有与v88有限风险例矛盾。

因此选定坐标有

R_f(t)−R_*(t) → N/(N+1)+B_f ≥ 34/35。

这只是一个人工law中、选定坐标的帧均FM风险差，不是整个动作误差或实测数值。纳入原目标时乘1000/192，其它G坐标相对Bayes的FM超额非负，不能取消该下界。

## 3. 原九项、端点误差与积分边界

特定静态Gaussian law下，Bayes后验均值同时最小化FM平方和semantic Huber；选定端点各帧m_t，其它G端点0，四个G时间项全0，故v85–v88的完整G相关原九项最优性仍成立。E producer固定，E三时间项及FM/Huber的E部分均保留且在比较中相同。没有一般地把九项最优替成FM均值。

原端点A=X−tf，故选定坐标

E[(A_i−b)²]=t² E[(V_i−f_i)²]。

固定场风险虽有正差，其原始归一化端点MSE仍为O(t²)趋0。所有G field分量若有统一L²包络，则A_{i+1}−A_i=t[(Z_{i+1}−Z_i)−(f_{i+1}−f_i)]。固定有限AA统计下，实数SO(3)相邻旋转距离不超过缩放AA差；因此角速度平方误差O(t²)，固定34帧差分/非负权重/top-k使G acc/jerk/tail也O(t²)。这是有效principal旋转/统计假设下的解析界，**不是加载统计或FP32分支认证**。

原h_δ(z)=δ smooth_l1(z/δ)≤z²/(2δ)、δ=.1，固定semantic权重使G Huber也O(t²)。G时间项非负而Bayes为0，Huber为Gaussian风险最小；它们不能抵消上述FM下界，但在端点局部趋0。E-only项原样不变。

在原ideal uniform时间下，选定坐标积分为

∫₀^η [R_f(t)−R_*(t)]dt = [N/(N+1)+B_f]η+o(η)。

完整九项得到选定FM的加权正下界；所有分量有上述矩控制时，近端点全部超额亦有限、为O(η)。每个固定连续场会在某个**依赖该场**的低t区间有正总体差距，但没有得到统一区间宽度、无限风险或固定正的全局不可约下界。

尤其，field边界差距不直接意味着端点姿态非零误差、幅度不足或运动帧jerk偏大。静态例中的这些原始误差还在趋0；真实rollout/数据几何/协调均未测。

## 4. 连续函数序列可逼近总体风险，但不是实际网络构造

只作证明，取连续χ_δ(t)，在[0,δ]为0、[2δ,1]为1，中间连续过渡。令h的选定G坐标为−mean(g)，其它G坐标0，并构造

f_δ=(1−χ_δ)h+χ_δ f*。

h只读原始可见g，不读隐藏b/标签；每个δ>0时，含1/t的Bayes表达式在近0处不被使用，故f_δ是连续input/time函数。沿此law，h有统一二阶矩，E|f*|²≤E|V|²也统一有界；2δ以上恰为Bayes，以下FM超额O(1)，端点Huber/G temporal为O(t²)。完整九项总体超额O(δ)。

所以足够丰富的连续函数类，其总体风险下确界可等于Bayes下界，而本law中没有一个固定连续函数取到它。**没有声称固定大小/有限范数的原Transformer能实现这一序列**；其复杂度/增益代价未知。所有t和原loss在证明中都保留；χ_δ是函数族的数学构造，**不是实际时间截断、loss重加权、求解器修改或推理方案**。

## 5. 满秩FM反例限制普遍性

若干净G/E各坐标改为独立N(0,τ²)、联合协方差满秩（同样不是实测动作），一个G坐标只有原x=(1−t)B+tZ，E不额外提供相关信息。其FM Bayes field为

f*(x,t)=[t−(1−t)τ²]/[t²+(1−t)²τ²]·x，

风险为τ²/[t²+(1−t)²τ²]→1。分母在[0,1]保持正，f*在0处连续延拓为−x，故没有上述正FM连续性差距。

这是反驳“所有clean law/有限连续FM场都有该gap”的**FM层面反例**；非静态序列的完整九项最优不一般等于这个均值，不据此宣称全九项最优或动作质量。正例中的退化收缩支撑重要，实际数据秩、E producer与网络近似宽度均UNKNOWN。

## 6. 收益、退化与全部成本

| 项目 | 本轮结果与限制 |
|---|---|
| 收益 | 解释有限风险Bayes规则与固定有限连续场可有逐t差距，并闭合积分/非普遍性；无动作收益 |
| 退化/风险 | 极限差距不等于整体不可约误差，field loss不能直接解释真实幅度/jerk；复杂度代价未测 |
| 姿态、幅度、表情 | NOT_MEASURED，静态人工law不是人体运动或完整rollout证据 |
| 自然度、协调 | NOT_MEASURED / NOT_ESTABLISHED |
| 原目标 | 原九项权重/192分母/mask/sem/ideal uniform t均保持，无采样/权重/求解器/default改动 |
| 调用/时间 | 模型/数组/权重/forward/AD/更新/远端0；研究计算/实验准备/LAN传输0秒；本机手工/文档协调非零、整轮墙钟未全程计时 |
| 后续方法成本 | 参数/增益/状态、样本/全部E/G/shared/private-audio调用、BN/EMA/RNG、内存/FLOPs/IO/延迟、准备/双向传输及全部质量仍须核算 |

I/AT各755更新、v5回退1115/1039/1268、六比较17340代价/30核心/全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原neural最终RNG/flags、IO11/observer UNKNOWN，旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED；v79实际Python/helper退出与quota UNKNOWN；v83准备超限及static helper身份/RSS/IO未知保持。410条前继绑定含重复逐字节核验，不改旧数据/权重/SHA/STOP/claim/null/未知计数与用户改动。

判决：**STATIC_LAW_TIME_RESOLVED_CONTINUITY_GAP_FINITE_INTEGRATED_COST_NOT_UNIVERSAL**。没有实现/训练准入或准备队列，不重开v79/v83，不永久禁训。

## 唯一下一步

**ONE_FLOW_FIELD_PRECONDITIONING_PRIMARY_SCREEN**：先排重，再发现至多两项原始flow/velocity-field预条件方法与官方固定源码，核对变量/时间/输入输出scale、原field目标是否保持或暗改loss/时间权重、原生正负证据、增益与全部参数/样本/调用/状态/推理代价及G/E迁移边界。没有映射推导不把EDM/DDPM公式当当前FM；不重复CDM/Imagen增强、高阶FM或ConFIG优化器预条件，不以论文可得性准入。一次完整来源筛查，无数组/权重/AD/模拟/远端/实现/训练/新预算或默认推理改变。

证据：[final_state](../../logs/c010_finite_field_clean_endpoint_continuity_gap_JSON_20261109_v1/final_state.json)、[gap_derivation](../../logs/c010_finite_field_clean_endpoint_continuity_gap_JSON_20261109_v1/clean_endpoint_gap_derivation.json)、[full9_integral](../../logs/c010_finite_field_clean_endpoint_continuity_gap_JSON_20261109_v1/full9_and_integrated_boundary.json)、[fullrank_limit](../../logs/c010_finite_field_clean_endpoint_continuity_gap_JSON_20261109_v1/full_rank_scope_counterexample.json)、[quality_cost](../../logs/c010_finite_field_clean_endpoint_continuity_gap_JSON_20261109_v1/quality_cost_and_boundaries.json)、[next](../../logs/c010_finite_field_clean_endpoint_continuity_gap_JSON_20261109_v1/next_single_unit.json)。
