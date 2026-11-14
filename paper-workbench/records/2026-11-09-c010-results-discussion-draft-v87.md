# C-010 结果与讨论 v87：G-only额外噪声级调制的完整设计筛查

2026-11-09。承接[v86](2026-11-09-c010-results-discussion-draft-v86.md)唯一单元，一次完成机制、接口、隔离、控制、原九项和全部成本筛查；没有实现准备任务拆分，没有模型/数组/AD/模拟/远端或新预算。

## 判决与减少的不确定性

**现有G stylization有局部条件乘性交互能力，但e₀=0不能同时担保“更新后保持native”与“native动作改善”。** 只训练新增级别向量并冻结全部旧功能路径时，s=0保持原函数，因而该分支没有改善原生抖动/幅度的机制；训练旧G参数时，e₀=0不再保护旧函数。实际E9的交互响应、状态隔离和全部动作质量仍未知，不准入实现/训练。

另一个已消除的控制歧义是：只改shift虽然在局部预激活上没有乘性交互，经过原有SiLU后仍可出现条件×level交互，**不能当端到端“无交互”对照**。真正输出加性对照可以满足零混合差分，却只有141参数，与候选2048参数不匹配，差异不能单独归因于乘法。

## 1. 单一候选及冻结实际路径

候选仅在G time/person embedding完成后加e_s=s·v，v∈R²⁰⁴⁸、初始0，所有G block共用一向量。s为额外条件噪声级，**不是flow time t、隐藏噪声实现或oracle E质量**；本轮不选s值、分布或扰动时间日程。s形状[B]、v[2048]、e_s[B,2048]，只在现有stylization内部沿T广播。既有time/person embedding与流时间恢复公式不变，不把s装进t。

冻结配置d=512、time_embed_dim=4d=2048、8层、transformer_encoder、mlp_includeX；每层self-attention与FFN各一个StylizationBlock，共**16个活跃G stylization调用**，当前encoder路由没有活跃cross-attention。G条件C通过exp_cond/add_cond进入条件投影，与G latent混合后可影响这些模块输入。

假想接口只把独立研究keyword沿joint.forward→_forward_impl→encoder_ges.forward送到G embedding位置，**不送E或shared/private audio**，不写共享opt mode，也不修改实际源码/默认推理。新增v的checkpoint key需研究入口明确初始化并绑定，旧key身份/strict/legacy/partial守卫不可放宽。s=0设计应绕开新增算术以尽量保留原图；精度/kernel/随机性及原运行flags仍须见证，本轮不认证bitwise恒等。

E先运行，C仍为detach的预测endpoint；自由E才能受扰动，已知位置恢复提供U。mask、可见GT范围、完整X_G、音频、t、语义/length和原loss不变。提供U不变不等于全known预测field或未来attention自治：全局G embedding仍可能改变中间量，known field本来不受该自由loss监督。

来源见[source_certificate](../../logs/c010_G_only_level_modulation_design_JSON_20261109_v1/source_certificate.json)：Transformer74–99/103–130/171–182/251–350/370–483/507–603/748–857；Trainer343–507/564–586/965。冻结配置实际**addHubert=true、encode_hubert=true、expAddHubert=false**；所以G有私有HuBERT Conv/BatchNorm，先前列出的expAddHubert重置add_cond分支不是此配置的活跃路由。配置不认证原neural最终flags/RNG，不声称当前用户源码等于快照。

## 2. 局部能力证明及边界

在同一emb=e下夹持两份由条件产生的block输入h₁,h₂，记r_i=LN(h_i)，a_s=scale(e+s·v)，b_s=shift(e+s·v)。在out_layers之前，

u_i(s)=(1+a_s)⊙r_i+b_s，

Δ_sΔ_hu=(a_s−a₀)⊙(r₁−r₂)。

某坐标若normalized条件对比不为0且scale随s改变，则混合对比不为0。现有SiLU→Linear的scale路径容许这种情况：选e=0、v某选中分量为正、该scale投影系数非零，SiLU(sv)即可产生变化。这是**夹持输入下的模块局部能力**，不是完整Transformer权重构造，更不是实际E9效果。上游可能不传C差异，LN可能消掉有关方向，后续SiLU、输出矩阵/最终读出也可能抵消或置零。

v初始0时所有level的embedding完全相同，输入C_s仍可能不同。源码zero_module仅保证从头构造的某些输出投影初始0；不能推断训练后E9仍为0，也未认证v梯度非零或这种交互有用。未运行AD、随机采样、符号程序或前向。

## 3. 因果控制与不能偷渡的结论

| 控制/候选 | 定义 | 能解释什么与代价 |
|---|---|---|
| N：无level | 原f_θ(S,C) | native基线，无新增参数；重训后的identity另证 |
| A：真正输出加性 | f_A=f_θ(S,C)+s·u，u∈R¹⁴¹、跨帧重复 | 固定S/权重/耦合随机性下Δ_sΔ_Cf_A=0；只有141参数，与M不等容量/代价，不能据此纯归因乘法 |
| S：局部shift中介 | scale仍用e，shift用e+s·v | 与M同为2048新参数；夹持h时预激活混合对比0，但后续SiLU可重生交互，不能充当端到端零交互null |
| M：scale＋shift | 两分支都用e+s·v | 本候选，具有局部乘性交互可能；尚无实际源绑定响应/质量证据 |

以后若观察交互，应在完整S（含X_G）、t、producer、模式/buffer及耦合随机性固定时测[f(C₁,s₁)−f(C₀,s₁)]−[f(C₁,0)−f(C₀,0)]。这是值交互，不自动解释真实抖动/幅度；C干预合法性、完整rollout和质量须另有证据。此处没有选case/level/步数或启动实验合同，以上为本次设计的完整控制判决，不留下接口准备子队列。

## 4. 零级恒等、参数更新与状态隔离

**V-only冻结分支：** 只训练v，旧G/E/shared/private-audio参数及功能状态全部冻结、同模式/随机性/精度，s=0在数学上恒为旧G函数。因此相同原生推理的完整rollout也保持旧值，不能把它宣称为native姿态、幅度、表情或协调改善。s>0部署是不同策略/分布，当前没有采用它的证据或推理更改。

**更新G分支：** 即使e₀=0，g_(θ_new)(S,C,0)仍可能不同于g_(θ_old)。存在性反例只需改变原G最终Linear输出bias，s=0输入不变但field已变；没有实际执行更新。正native曝光/原九项监督是有限共享风险中的软折中，v86已给反例，不是输出或质量守卫。故不从零级设计推导native安全，更不准入新训练。

**仅detach不够隔离：** C的detach只切一条梯度边；未冻结shared audio仍可能经G梯度更新。Trainer965原Adam包含encoder.parameters()，564–575反向/clip/step作用原encoder；584的train_mode对整个encoder调用train()。G私有HuBERT有BatchNorm，requires_grad=False不会自动阻止running状态变化或train-time batch统计依赖。要主张功能冻结，必须连参数归属、train/eval及buffer、optimizer、RNG/precision、finally恢复全部闭合；源码审查不是runtime认证。

## 5. 原九项和全部成本

原FM1000、G vel1000/tail250/acc500/jerk100、E vel1000/acc500/jerk100、semantic Huber100，192分母和原mask/权重不变，不加一致性或级别辅助loss。E-only项在纯G研究中是固定加法项，仍须报告，不因“不对v求导”而删去。

候选新增**2048参数**，不添E/shared参数或Transformer层；每个G调用额外一次B×2048的标量乘/加，既有16个embedding consumer次数/维度不变，绝不是省去这些开销。FP32参数+梯度+Adam两moment的手工张量存储下界为4×2048×4=**32768字节**；不含master副本/allocator/checkpoint/activation/autograd，**不是实测RSS**。A只有141新参数；S同2048参数，但功能与kernel代价仍不相同。

v-only仍需G激活及向v回传，并非零训练成本；更新G另需旧G参数/梯度/优化器状态，其总量未在未读权重的情况下假造。多view/控制重复E/G/shared/private-HuBERT成本；只有缓存/分支等价被独立认证后才能按一次E/shared加多次G核算，G私有HuBERT亦不能免费省略。原生/噪声样本曝光、全部更新数、clipping、BN/RNG/flags/checkpoint、FLOPs/内存/IO/延迟、teacher/EMA若引入、准备与双向运输都须单列；当前未选teacher/EMA。

| 本轮质量/成本 | 状态 |
|---|---|
| 收益 | 确认局部机制位置与控制/隔离边界；没有动作质量收益 |
| 退化 | G更新/状态漂移可改变native与E信号响应，实际发生率/幅度未测 |
| 姿态、幅度、表情 | NOT_MEASURED；数学函数恒等不能冒充改善 |
| 自然度、协调 | NOT_MEASURED / NOT_ESTABLISHED |
| 模型/数组/权重/forward/AD/更新/远端 | 全部0 |
| 研究计算/实验准备/LAN传输 | 全部0秒；本机源/手工/文档协调非零、整轮墙钟未全程计时 |

I/AT各755更新，v5回退1115/1039/1268、六比较17340代价/30核心/全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原neural最终RNG/flags、IO11/observer UNKNOWN，旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED；v79实际Python/helper退出与quota UNKNOWN；v83准备超限及static helper身份/RSS/IO未知保持。378条前继绑定含重复逐字节核验，不改旧数据/权重/SHA/STOP/claim/null/未知计数或用户改动。

判决：**LOCAL_INTERACTION_CAPABLE_BUT_NATIVE_S0_IMPROVEMENT_NOT_ADMITTED**。完成本设计筛查，V-only unchanged-native改善论证为NO-GO；更新G没有native保证、当前不准入。不是永久禁训/关闭所有level-aware研究，但不以e₀=0开实现准备。v79/v83不补plan/修改/执行/重试/v2/regrant。

## 唯一下一步

**ONE_FLOW_TIME_INTEGRATED_CONDITION_NOISE_RISK_SCREEN**：v86反例固定单t，尚未回答完整连续flow-time总体风险。用同一冻结源/静态law引理，比较native、符号常数绝对E条件噪声、符号t缩放噪声在t→0/t→1的原九项风险可积性，检验持续共享条件增益是否出现有限风险障碍，并把风险驱动的信号衰减与真实动作幅度/抖动分开。一次完整手工审查，不选数值sigma，不重做v77 native残差平稳性/不可约分解、donor/Hessian/nuisance或本接口筛查；无载荷/模型/AD/模拟/远端/实现/训练/新预算。

证据：[final_state](../../logs/c010_G_only_level_modulation_design_JSON_20261109_v1/final_state.json)、[complete_design](../../logs/c010_G_only_level_modulation_design_JSON_20261109_v1/complete_design_and_controls.json)、[zero_level_verdict](../../logs/c010_G_only_level_modulation_design_JSON_20261109_v1/native_zero_level_and_isolation_verdict.json)、[quality_cost](../../logs/c010_G_only_level_modulation_design_JSON_20261109_v1/quality_cost_and_boundaries.json)、[next](../../logs/c010_G_only_level_modulation_design_JSON_20261109_v1/next_single_unit.json)。
