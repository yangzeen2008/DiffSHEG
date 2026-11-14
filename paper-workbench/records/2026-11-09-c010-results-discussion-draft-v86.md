# C-010 结果与讨论 v86：显式噪声级、原生风险与有限共享容量

2026-11-09。承接[v85](2026-11-09-c010-results-discussion-draft-v85.md)的唯一下一单元。冻结源、手工条件风险分析；没有读取研究数组/权重、运行模型/AD/模拟或远端，没有新预算。

## 结论与减少的不确定性

**显式额外条件噪声级s允许“每一级有自己的最佳响应”，但不自动保护有限共享网络的原生风险。** 在可同时表示各级Bayes选择器、达到精确总体最优且原生s=0有正概率的函数类中，原生最优风险可保持；三参数共享族的原九项反例却使原生风险严格上升，即使s已可见、原生样本未消失。信息可分辨、函数可同时表示、训练能达到和动作质量受益必须分开。

当前冻结接收器没有独立s入口；flow time t不能代替s。保留“G-only显式级别调制”的条件性研究方向，尚不准入实现/训练，不选择sigma或teacher。独立噪声是条件信息的garbling，在相同目标/动作空间下不会降低无限制Bayes风险；潜在实践收益须来自有限容量、优化/泛化或另有证据的部署law，而非凭空增加信息。

## 1. 原生分支保护的充分条件

S保留实际G可见信息（含完整X_G、音频、person/time/位置和mask后的提供前缀），不额外暴露自由GT、X_E或E field。令C_s是native预测E条件经额外噪声后的输入，已知位置仍恢复提供U。s为观测到的额外噪声级，不是隐藏噪声实现，也不是桥时间t；**s=0仅表示不给当前预测E再加噪声，不是oracle E**。E producer及其它条件路径固定，讨论G动作最佳响应。

设ν为level分布，ν({0})=p₀>0；P₀必须恰为需要保护的原生(S,C₀,𝒴,mask,权重)law。level独立抽取足以保持该case law；若按case内容选level，正概率本身不足，须证明law或重加权。𝒴包含V_G及接收器看不到的语义/其它loss权重。原九项及原桥时间分布不改，不加跨级相等损失、不额外耦合参数正则或全局状态。

令B_s为level s的总体Bayes风险，h_s(S,C_s)=h(S,C_s,s)。假设风险可积、条件最小值有联合可测选择器，函数类可同时表示这些选择器，且精确总体最优达到各级风险下界之积分。则

R(h)−∫B_sν(ds)=∫[R_s(h_s)−B_s]ν(ds) ≥ p₀[R₀(h₀)−B₀] ≥ 0。

左侧为0时，原生超额风险为0；其它level仅ν几乎处处最优，不凭此断言每个连续level都被认证。不要求h_s跨级相等。若ν({0})=0，在无限制可测函数类中只改变s=0输出不会改变训练风险；不能声称保护原生点。连续网络的极限/支撑稳定性需另证，不能用此零测集例子冒充其具体行为。

这个结论只保证原目标的Bayes风险，不保证与现有checkpoint逐点输出相同；最优解非唯一时也不保证各单项相同。它更不保证有限样本SGD、有限Transformer、早停、权重衰减、共享音频/producer更新及可变buffer满足条件，也不保证姿态/幅度/表情/协调质量。

## 2. 加噪没有免费的Bayes信息收益

若C_s~Q_s(·|S,C₀)，𝒴 ⟂ C_s | (S,C₀)，level与case独立、目标law/动作空间/loss不变，s和C不额外直接改loss函数，则B_s≥B₀。证明是原生观察者可自行抽C_s再调用任何level-s策略；其原生条件风险最小值不会大于这一随机动作的风险。即使角度/top-k损失非凸，随机动作的平均风险也不可能低于逐点动作最小值，因此不需偷换成平方损失。固定E-only项在各级具有相同无条件期望，不是删去原九项。

这不否认有限学习器可能从增强获益，也不把训练额外噪声law说成native E误差law。它只排除“独立加噪使理想接收器得到更多目标信息”的解释；部署分布改变需独立证据。

## 3. 原九项下的可表示正例、缺level冲突与有限共享反例

复用v85已证明的静态Gaussian桥作为引理，不重新做nuisance/同标签证明：无前缀K=0、N=34全有效帧，固定真实可见音频/H/person/sem、完整X_G；G一个坐标的干净目标b跨帧恒定，其余G坐标0；E一个信号坐标干净b，数学producer F_E=0。各独立Gaussian桥噪声仍保留。**这不是known20/实际BEAT/E9 law或Transformer权重实现。** 通用风险定理适用任意固定合法前缀；本显式全九项构造只用源码允许的无前缀分支。

固定0<t<1、ℓ=1−t，b~N(0,τ²)，g_i=ℓb+tZ_Gi，c=ℓb+tZ_E。设level取{0,s₁}，s₁>0为符号、p₀∈(0,1)，c_s=c+sε，ε为独立标准Gaussian；**没有选数值sigma或运行抽样**。

v_g=(τ⁻²+Nℓ²/t²)⁻¹，m_g=v_gℓΣ_i g_i/t²；r=c_s−ℓm_g，q_s=t²+s²+ℓ²v_g，k_s=ℓv_g/q_s，v_s=v_g(t²+s²)/q_s。

b|(g,c_s,s)为均值m_g+k_s r、方差v_s的Gaussian。每级原九项G最优端点a*_s=m_g+k_s r：FM平方与semantic Huber在Gaussian对称中心共同最小；预测/真实G端点分别跨34帧静态，经固定AA mean/std后G vel/tail/acc/jerk全部为0；E-only项固定。这一特定law允许用条件均值表述完整九项最优，**不是一般目标定理**。

缺少s时，两级的r条件密度均在整条实线上为正，却k₀≠k_s₁；对相同(g,c_s)要求不同唯一最优端点。故即使无限制的level-blind函数也无法同时实现二者，噪声输入值不能精确揭示其level。有s的无限制函数a*(s,g,c_s)=m_g+k_s r可以同时实现；此构造中独立的两级斜率已经足够。

现在授予s的完整one-hot信息，甚至授予完整g的解析m_g/r预处理，限制为仅三参数共享族

a_θ=m_g+αr+δ₀1{s=0}+δ₁1{s=s₁}。

它有level相关截距但没有level×r交互。**这是抽象容量反例，不是把真实非线性Transformer等同线性族。** 对每个α，误差Gaussian关于δ_s对称，square+Huber偶凸，正FM保证最优δ₀=δ₁=0。令

V_s(α)=v_g+q_sα²−2ℓv_gα=v_s+q_s(α−k_s)²。

共享静态端点的完整G相关风险为

R_s(α)=A V_s(α)+B E[h_δ(w√V_s(α) U)]+常数，U~N(0,1)，A=1000/(192t²)>0，B=100/192，w=1+sem固定正数，δ=.1。

h_δ(z)=δ smooth_l1(z/δ)正是原semantic Huber口径。Gaussian Huber期望对方差非减：增加独立Gaussian并条件Jensen即得；FM使风险严格凸。每级唯一最小为k_s，导数在其下严格负、其上严格正。因此混合p₀R₀+(1−p₀)R_s₁的唯一最小满足

k_s₁ < α_mix < k₀。

其native FM超额风险恰为Aq₀(α_mix−k₀)²>0；native Huber非减，四个G时间项仍0，E-only项不变，所以**原九项native总风险严格恶化**。不能把纯FM的混合斜率闭式公式代入完整九项；这里始终保留Huber期望，仅用严格凸/导数符号定位最小值。

这完成了三个不同问题的判别：缺level可有信息歧义；有level的充分函数类可以兼容；有level且p₀>0仍可因共享容量被迫折中。加入能依level改变斜率的交互可解除此例的表示冲突，但它的参数/调用/训练/内存成本及实际Transformer最优性不是免费结论。

## 4. 与冻结实际接收器的接口边界

核验[source_certificate](../../logs/c010_noise_level_receiver_risk_compatibility_JSON_20261109_v1/source_certificate.json)。UniDiffuser _forward_impl748–829与public forward831–849仅有flow timesteps，没有独立额外噪声级s；MotionTransformer507–546解析exp_cond/add_cond，568–603由flow time/person生成emb后进入decoder。训练桥88–160独立采t、用1000t嵌入并用t恢复x0，不能借改t来冒充额外噪声级而又宣称合同未变。

StylizationBlock74–99确有norm(h)×(1+scale(emb))+shift(emb)的乘性路径，随后非线性/dropout/output；它说明未来级别调制有可审查的机制位置，不证明有限网络已能精确表示所有k_s。当前emb没有s；add_cond的拼接具有既定维度语义，且expAddHubert分支在818–819重置传往G的add_cond。不能仅往字典添标量就宣称级别已正确送达G且未改其它路径。以上是冻结快照事实，不宣称当前用户文件等同，不作实现。

## 5. 收益、退化、质量与全部成本

| 维度 | 本轮确定 | 仍未知/代价 |
|---|---|---|
| level信息 | 显式s可解除构造中两级条件law歧义 | 不增加目标Bayes信息；native C仍是预测E |
| 原生目标 | 充分函数类+精确最优+p₀及law匹配可保留B₀ | 有s的有限共享族仍可严格损害native原九项；实际网络/SGD未知 |
| 姿态/幅度/表情 | 没有质量改善观测 | 静态构造只是风险反例，不是人体动作/完整rollout证据 |
| 自然度/协调 | NOT_MEASURED / NOT_ESTABLISHED | 不因原目标最优或加level声称保留 |
| 样本/训练 | 无forward/AD/更新/研究数组/权重 | 各级样本与native曝光、更新总数/重加权必须冻结；不能复用旧余额 |
| 参数/状态/调用 | 本轮未添加任何参数或改变默认推理 | level embedding、E/G/shared/private-audio、teacher/EMA/BN/buffer/RNG、FLOPs/内存/IO/延迟均须独立核算 |
| 时间/运输 | 研究计算0、实验准备0、LAN传输0 | 本机源/手工分析/文档协调非零、整轮墙钟未全程计时；与实验准备分开 |

I/AT各755更新，v5回退1115/1039/1268、六比较17340代价/30核心及全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原neural最终RNG/flags、IO11/observer UNKNOWN，旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED；v79实际Python/helper native退出与quota UNKNOWN；v83准备超限及static helper身份/RSS/IO未知保持。362条前继绑定（含重复）逐字节核验，旧数据/权重/SHA/STOP/claim/null/未知计数与用户改动不变。

判决：**LEVEL_OBSERVATION_COMPATIBLE_IN_UNRESTRICTED_CLASS_FINITE_SHARING_NO_GUARANTEE**。只保留G-only独立level调制的完整设计筛查，不准入实现/训练；不是永久禁训。v79/v83保持冻结，不补plan/修改/执行/重试/v2/regrant，不形成新的准备任务拆分队列。

## 唯一下一步

**ONE_G_ONLY_ADDED_LEVEL_MODULATION_COMPLETE_DESIGN_SCREEN**：一次完整冻结源/手工设计筛查，独立e_s仅加到G现有stylization embedding，要求e₀=0；与缺level、只有level加性输入的控制比较。一次查完signature/shape、真实level×条件交互或障碍、flow t、E/shared/private-audio隔离、已知提供U/detach、原九项和全部参数/状态/样本/调用/延迟成本。明确“固定旧权重时e₀=0的值恒等”与“更新共享权重/buffer后native保持”不同；给完整研究设计go/no-go，不拆接口准备队列、不选择sigma/teacher、不执行/启动新预算或声称实际质量改善。

证据：[final_state](../../logs/c010_noise_level_receiver_risk_compatibility_JSON_20261109_v1/final_state.json)、[risk_theorem](../../logs/c010_noise_level_receiver_risk_compatibility_JSON_20261109_v1/levelwise_risk_theorem.json)、[full9_counterexample](../../logs/c010_noise_level_receiver_risk_compatibility_JSON_20261109_v1/shared_capacity_full9_counterexample.json)、[quality_cost](../../logs/c010_noise_level_receiver_risk_compatibility_JSON_20261109_v1/quality_cost_and_boundaries.json)、[next](../../logs/c010_noise_level_receiver_risk_compatibility_JSON_20261109_v1/next_single_unit.json)。
