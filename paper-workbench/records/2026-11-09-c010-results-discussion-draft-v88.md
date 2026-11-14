# C-010 结果与讨论 v88：完整桥时间下的条件噪声风险可积性

2026-11-09。承接[v87](2026-11-09-c010-results-discussion-draft-v87.md)唯一单元。冻结源和手工积分/极限推导，没有运行积分器、符号程序、模拟、模型/AD/数组/远端或新预算。

## 结论与减少的不确定性

**绝对条件噪声使“保持非零端点条件增益”的一类接收器在t→0产生无限理想总体FM风险，但不使所有接收器或原FM架构必然发散。** 允许按时间适配的Bayes规则仍有有限原九项风险；源码直接预测field，再用X_G−t·f_G恢复端点，有限场增益对应的是随t衰减的端点增益，不能套用固定端点增益反例。

时间缩放噪声可移除此受限族的可积性障碍，但不自动保留信息，更不构成真实抖动/幅度改善证据。本轮给出了发散例、有限反例、两端极限和原九项的闭合边界。**没有认证实际E9发散、条件增益、动作幅度退化或噪声日程准入。**

## 1. 冻结来源与精确问题

[source_certificate](../../logs/c010_flow_time_integrated_condition_noise_risk_JSON_20261109_v1/source_certificate.json)：flow_matching.training_losses88–160忽略外来DDPM sampler t，内部torch.rand抽flow time，X=(1−t)B+tZ，V=Z−B，直接model_output预测field，x0_pred=X−t·model_output。没有为本分析加t下限、时间权重或改采样器。

以下t~Uniform(0,1)是**理想连续实数分析**，端点只作极限；实际float随机网格、t=0事件、FP32溢出/稳定性与原最终RNG/flags未认证。G forward507–603使用sinusoidal time embedding及有限层，不是把预测干净端点除以t。795–809的native C仍是detach的E endpoint，known处恢复提供U。

复用v85/v86静态Gaussian桥引理，**明确是无前缀K=0分支，N=34帧、固定真实可见音频/H/person/sem、完整X_G；不是known20/实际BEAT law或E9权重实现**。G一个坐标的干净b跨帧重复，b~N(0,τ²)、τ>0，其余G干净坐标0；E一个信号干净坐标b，其余0，数学E producer0。ℓ=1−t，g_i=ℓb+tZ_Gi，native c=ℓb+tZ_E。t、b、各独立Z与额外ε相互独立。

比较native（σ=0）、绝对噪声c_β=c+σε（β=0）和时间缩放c_β=c+σtε（β=1）；一般写c_β=c+σt^βε，ε~N(0,1)、σ>0为符号。**没有选择数值sigma或把该噪声law说成native E误差law。**

## 2. 不适配的持续端点增益：低t发散只对这个族成立

完整g下

v_g=τ²t²/(t²+Nτ²ℓ²)，m_g=v_gℓΣ_i g_i/t²，

k₀=ℓv_g/(t²+ℓ²v_g)，v_native=v_g t²/(t²+ℓ²v_g)。

把native最优端点公式不作level适配地用到加噪输入：a_bad=m_g+k₀(c_β−ℓm_g)。由于新ε独立，其端点误差方差**恰为**v_native+k₀²σ²t^(2β)，不是局部Taylor近似。因此该G坐标的原FM加权风险为

(1000/192)[v_native/t²+σ²k₀²t^(2β−2)]。

t→0时v_g~t²/N、k₀→1/(N+1)、v_native/t²→1/(N+1)。β=0的附加风险像正系数/t²，积分发散；若只作假想下截η的手工诊断，其附加积分渐近为(1000/192)σ²/[(N+1)²η]，本轮**未引入该截断**。β=1则附加项为(1000/192)σ²k₀²，有界且积分有限。

两类a_bad均跨运动帧静态，目标b也静态，固定AA统计后G vel/tail/acc/jerk仍恰为0；绝对噪声的Huber有限，E-only项固定有限，非负项不能抵消FM发散。这保留原九项，不用降低jerk或删掉表达式损失解释风险。t→1时v_g→τ²、k₀~ℓτ²、v_native/t²→τ²，两个日程均无高t发散。

一般只对**精确线性且外部噪声独立于原误差**的端点响应α(t)σt^βε，若α(t)~a t^γ、a≠0，uniform时间下额外FM被积项阶数为t^[2(γ+β)−2]。低t可积当且仅当γ+β>1/2，等号为对数发散。不能把这当作任意非线性E9的已测定律，也没有重做v81曲率展开。

这证明合法无前缀条件分支上的障碍；若这样的接收器用于正概率分支，非负总体风险同样发散。**这不是对实际E9或实测训练loss的结论。**

## 3. 按时间适配的Bayes规则：绝对噪声也有有限原九项风险

设q_β=t²+σ²t^(2β)+ℓ²v_g，k_β=ℓv_g/q_β，v_β=v_g(t²+σ²t^(2β))/q_β。则b|(g,c_β,t)为均值a*_β=m_g+k_β(c_β−ℓm_g)、方差v_β的Gaussian。此特定law中Gaussian对称中心同时最小化FM平方与原semantic Huber，静态端点使四个G时间项0，故它也是完整G相关原九项的最优动作；一般law不允许如此替换。

0≤v_β≤v_g，且

v_g/t²=τ²/(t²+Nτ²(1−t)²)

在闭区间[0,1]的连续延拓有界（分母不会为0）。所以native、绝对和t缩放的最优G FM积分均有限。原h_δ(z)=δ smooth_l1(z/δ)满足h_δ(z)≤z²/(2δ)，δ=.1；固定w=1+sem>0时，E h_δ(w(a*_β−b))≤w²v_β/(2δ)，亦有限且低t为O(t²)。G四时间项0；固定E预测的原FM、Huber、三时间项在有限有效统计下具有有限Gaussian矩。完整九项风险因此有限。

| t→0 | 最优端点条件增益k | 条件场方差v/t²极限（乘原FM1000/192） |
|---|---|---|
| native | 1/(N+1) | 1/(N+1) |
| 绝对σ>0 | k~t²/(Nσ²) | 1/N |
| t缩放σ>0 | 1/[N(1+σ²)+1] | (1+σ²)/[N(1+σ²)+1] |

三者t→1都k→0、v/t²→τ²。绝对扰动使该law的最优低t端点增益趋0；时间缩放允许非零极限增益，但两者相对native均损失条件信息。**“条件增益衰减”不是完整动作幅度缩小，也不是实际段内抖动归因。** native的非零端点gain作用于随t缩小的联合支撑；不能只看偏导就忽略输入分布。

## 4. 原始field参数化为何不必发散

源码原生输出f_G，端点A_G=X_G−t f_G。固定X_G,t时，**ΔA_G=−t Δf_G**。若场对条件有有界Lipschitz常数K(t)，绝对噪声下端点响应至多tK(t)σ|ε|，而不是前节非零常数端点增益。若native场风险可积，则

E||f(C_β)−V||² ≤ 2E||f(C₀)−V||² + 2K(t)²σ²t^(2β)E||ε||²。

对β=0/1，有界K足够得到有限FM积分。此处K是充分假设，**不是已测E9常数，也不是一般完整九项/质量保证**。本轮不认证有限权重的全局增益数值、FP32稳定性或额外噪声的真实分布。a_bad含隐式端点到场的1/t换算，未证明是有限checkpoint在t=0邻域可实现的函数。

另有不依赖K的有限风险存在证据：在源码参数空间令G/E最终Linear权重/bias为0，得到f_G=f_E=0；没有创建或改动模型。原target V=Z−B二阶矩有限；端点误差t(Z−B)令Huber有限；固定34帧的有效实数SO(3) principal角速度及其有限差分/tail有界、无1/t分母，表达式统计有限非退化时E有限差分平方亦有限。因为完全不使用被扰动条件，**任意上述绝对噪声不改变这个完整九项有限性证据**。它不是有用动作方案，更不能以忽略E或低活动宣称改善。

因而H_ABSOLUTE_NOISE_IMPLIES_UNAVOIDABLE_NATIVE_RISK_DIVERGENCE=false；真正成立的是受限持续端点增益族的可积性障碍。t缩放只修复该障碍，未证明native残差匹配、信号最优、有限网络可学或动作质量获益。

## 5. 收益、退化、代价与保留未知

| 项目 | 本轮证据与边界 |
|---|---|
| 收益 | 从单t推进至原理想连续t总体，区分受限族发散与可适配/直接field有限；没有实测收益 |
| 退化 | 加噪可降低该law低t端点信号增益，Bayes FM下界高于native；实际幅度/协调退化未测 |
| 姿态、幅度、表情 | NOT_MEASURED；静态人工law不是人体可行性或完整rollout证据 |
| 自然度、协调 | NOT_MEASURED / NOT_ESTABLISHED |
| 原目标 | 全九项/192分母/mask/sem保持；无t截断、sampler/loss权重、sigma、teacher、参数或默认推理改动 |
| 调用与时间 | 模型/数组/权重/forward/AD/更新/远端0；研究计算/实验准备/LAN传输0秒；本机手工/文档协调非零、整轮墙钟未全程计时 |
| 未来完整成本 | 参数/梯度/optimizer、样本与E/G/shared/private-audio调用、BN/EMA/RNG/flags、内存/FLOPs/IO/延迟、准备和双向运输及全部质量代价仍须冻结 |

I/AT各755更新、v5回退1115/1039/1268、六比较17340代价/30核心/全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原neural最终RNG/flags、IO11/observer UNKNOWN，旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED；v79实际Python/helper退出与quota UNKNOWN；v83准备超限及static helper身份/RSS/IO未知保持。394条前继绑定含重复逐字节核验，不动旧数据/权重/SHA/STOP/claim/null/未知计数与用户改动。

判决：**ABSOLUTE_NOISE_PERSISTENT_ENDPOINT_GAIN_DIVERGES_BUT_FINITE_ORIGINAL_FIELD_RECEIVERS_EXIST**。没有实现/训练准入或准备队列，不重开v79/v83；不以“无准入”停止研究，也不永久禁训。

## 唯一下一步

**ONE_FINITE_FIELD_CLEAN_ENDPOINT_CONTINUITY_GAP_REVIEW**：原生Bayes低t端点gain非零但输入联合支撑同时收缩，而实际有限接收器直接输出连续field。用同一冻结源/静态law、完整raw X_G/native C及原九项，手工检验固定有限连续场是否能达到逐t Bayes场风险极限，明确支配收敛/矩假设，并积分端点局部超额风险；不把不可精确表示说成无限风险或E9失败。不重做残差平稳性/不可约、donor/Hessian/nuisance、modulation接口或本日程阈值，不实施增益/时间重加权/t截断，无载荷/模型/AD/模拟/远端/训练/新预算。

证据：[final_state](../../logs/c010_flow_time_integrated_condition_noise_risk_JSON_20261109_v1/final_state.json)、[integrated_derivation](../../logs/c010_flow_time_integrated_condition_noise_risk_JSON_20261109_v1/integrated_risk_derivation.json)、[direct_field_boundary](../../logs/c010_flow_time_integrated_condition_noise_risk_JSON_20261109_v1/direct_field_and_finite_risk_boundary.json)、[quality_cost](../../logs/c010_flow_time_integrated_condition_noise_risk_JSON_20261109_v1/quality_cost_and_boundaries.json)、[next](../../logs/c010_flow_time_integrated_condition_noise_risk_JSON_20261109_v1/next_single_unit.json)。
