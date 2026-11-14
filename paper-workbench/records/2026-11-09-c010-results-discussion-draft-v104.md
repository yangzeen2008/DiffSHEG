# C-010 结果与讨论 v104：CPO期望约束与逐例质量门的迁移边界

2026-11-09。完成 ONE_CONSTRAINED_POLICY_EXPECTATION_VS_CASEWISE_GUARANTEE_PRIMARY_SCREEN，接续[v103](2026-11-09-c010-results-discussion-draft-v103.md)。[证据入口](../../logs/c010_CPO_expected_casewise_primary_JSON_20261109_v1/final_state.json)、[固定源码](../../logs/c010_CPO_expected_casewise_primary_JSON_20261109_v1/official_source_manifest.json)、[原文边界](../../logs/c010_CPO_expected_casewise_primary_JSON_20261109_v1/primary_guarantee_review.json)、[手工迁移审查](../../logs/c010_CPO_expected_casewise_primary_JSON_20261109_v1/native_transfer_review.json)。未运行CPO、模型、数组、AD、模拟或训练。

## 本轮判决

**CPO不直接提供当前2890逐例质量保护，也不是原clip/保存Adam与确定性RK4的即插即用更新。** 其期望约束即使精确满足，配对样本仍可退化；实际代码还含近似求解、采样与恢复分支。本轮拒绝直接移植，不把这推成所有期望目标无效，不重开旧投影/质量锥或真实失败rollout配方。

核验原文[Achiam等，CPO，arXiv:1705.10528v1](https://arxiv.org/abs/1705.10528v1)，并用[PMLR作者页](https://proceedings.mlr.press/v70/achiam17a.html)确认出处。下载PDF实际1,013,867字节，SHA-256 `3f93760d9b472af5b17f2f4b887950beaaad7fc501962390986857f242549a59`，18页；方法/证明/实验/参数14个整页完成视觉核验。官方作者仓库`jachiam/cpo`固定commit `5c83925a84bc21dfc9f8bceb82f85daf2937e595`，六文件Git blob与SHA-256均核验，源码仅作为文本读取。

## 1. 原方法真正保证什么

PDF2–6页定义的是折扣成本回报的期望约束。理想上界更新与实用式(10)分开：命题2允许上界d加含sqrt(2δ)、折扣及优势界的余项。算法1用样本估计、局部线性/二次近似、CG与回溯；可能出现不可行迭代并恢复。证明附录11–16页核验，有限状态/动作推导与实际连续Gaussian策略须分清。实验7–8、17页单成本，Gaussian策略、额外价值/成本估计器；5个Point/10个其余seed，约束接近边界而非每轨迹零违规。原生收益是约束/回报折衷较PDO稳定，不能运输成运动质量。每批50k/100k交互、价值/失败预测训练等成本非免费，也非DiffSHEG预算。

这些原生收益和限制同时保留。δ变小不自动成为零容差约束证书；样本估计满足不等于真实期望满足，更不是全部matched-case成本不增。正文的理想精确约束和实际近似算法不可合并成一句“每次迭代绝不违规”。

## 2. 固定官方代码实际怎样接受、恢复与计费

| 固定文件与行段 | 本轮静态观察及限制 |
|---|---|
| `algos/safe/cpo.py` | 选择ConjugateConstraintOptimizer及单safety_constraint接口；不是当前九项FM的clip→保存Adam1510。 |
| `policy_gradient_safe.py:238–305,321–376` | 调用策略KL及likelihood-ratio；sample mean reward/安全优势构造surrogate，另输入安全估计常数与按轨迹长度rescale。依赖rllab/Theano；未审计/执行外部依赖，不臆断其全部数值语义。 |
| `sampler_safe.py:215–247,450–468` | 折扣return/GAE、安全优势及样本均值；value/安全baseline等额外估计成本存在。没有逐一枚举本项目2890原坐标的gate。 |
| `conjugate_constraint_optimizer.py:125–137,380–435,589–748` | 默认CG10、回溯15、ratio0.8、accept_violation=false。正常线搜索检查样本loss/KL/线性成本并可恢复prev_param；不可行恢复分支调用line_search(False,True,True)，可忽略loss改善。恢复分支在check_nan后返回，没有正常分支相同的最终联合拒绝代码；这是该固定文本控制流，不是已复现故障。 |
| `experiments/CPO_point_gather.py` | GaussianMLP、reward与安全两baseline，50k batch、100迭代、4并行；示例配置不是一次廉价native纠错。README明确rllab接入。 |

不安装依赖、不执行example、不修外部源码。参数向量回退不能自动代表本项目BN/EMA/RNG/flags/Adam/进程退出的完整恢复；特别是当前neural最后状态UNKNOWN仍保持。论文单约束解析解、固定代码接口也不认证2890约束的求解资源。若试验时只检查少数成本再宣称全门满足，语义已变。

## 3. 自行推导的反例：精确期望约束与任意小KL仍可逐例退化

此节是纸面分析，不是论文实例、E9运动模型或新数值实验。令Z为标准Gaussian，单步行为旧a=Z，新a=h+sqrt(1−h²)Z，0<h<1；成本C(a)=a²，奖励R(a)=a。两策略都具有正Gaussian密度。

真实期望成本均为1，奖励期望从0升至h。新对旧的KL恰为−log(1−h²)/2，h趋0时趋0。故既有精确成本不增，也可有任意小的分布信赖域。

但在共同噪声Z=z下，成本差为h²(1−z²)+2h sqrt(1−h²)z，对所有z∈[0,1]严格为正。这一事件有正概率。**同一成本的真实期望通过不排除同噪声配对样本退化；增加reward或缩KL不能消除这一逻辑差异。** 此例只反证保证的迁移，没有九项/SO(3)/动作数据，不解释I/AT实际退化份额，也不推论总体分布学习无效。

正部另有清楚边界：若真实E[(qnew−qold)+]=0，非负性才推出该成本几乎处处不增；有限panel上的正部和为0也等价于panel逐例不增。但有限样本经验0不认证总体0，任意小正上界也不等于零容差门；这样重新定义成本仍需完整合法配对/原全部坐标与真实估计证书。本轮没有将正部变成新loss、teacher或门替代。

## 4. Native策略接口的三个不同选择

以下为根据固定native源与本轮概率对象的推断，不归因给CPO论文已证明。

1. 若把每个RK4 stage的场输出当“动作”，固定状态下native场为确定值。新旧不同的Dirac动作分布之间KL为无穷，不能直接套小Gaussian策略KL。此句只针对这个stage-policy定义，**不是说完整motion分布必然奇异**。
2. 若把初始高斯噪声当动作，其分布固定可有KL=0，但θ仍通过随参数变化的生成映射Fθ影响最终动作。把这些变化放进环境转移已不是同一个固定MDP的策略变化；latent KL不控制输出质量。
3. 若把完整生成序列的推前分布qθ当随机策略，分布可以存在，也可能有密度；但当前field调用/RK4图并不直接给其density ratio/KL、优势和误差界。需要新且完整的概率/估计/成本契约，不能用“初态有高斯”跳过。

三个对象不互换。不添加stage噪声、学习variance或改SDE来制造CPO接口，不以这种改动自动重开旧随机先验路线。原九项的field/桥目标与策略reward仍不同；保留项目原gate和I/AT/v5负结果。

## 5. 收益、全部代价、未知与唯一下一

本轮减少了“约束方法名称是否自带逐例保障”的不确定性：原证明对象、命题余项、近似实现、正常/恢复接受条件、native策略接口均已核清，并给出精确期望/小KL仍退化的可证伪反例。收益是排除无依据的直接迁移；没有新动作改善、机制责任份额、优化器可部署或资源通过结论。

未来任何相关方法均须计交互/重生成、reward与cost/baseline/失败模型、likelihood/KL/HVP/CG、回溯各次评估与参数恢复、全部四窗/历史/RK4、显存/RSS/参数和优化器状态、BN/EMA/RNG/IO/延迟与准备传输；本轮没有推算native峰值或把文献batch当授权预算。原六比较17340 costs/30core、I/AT755各、退化1115/1039/1268、全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。八项旧rollout/E287/E290负结果、FP32原0/2和FP64限定2/2不改。

原九项FM1000、Gvel1000/tail250/acc500/jerk100、Evel1000/acc500/jerk100、semantic Huber100，192分母、mask/known U、原RK4-50/SO(3)/rawE与默认推理全部保留。旧pose/幅度/表情/world-hand实测不被本轮无新测量抹去；自然度NOT_MEASURED、coordinationNOT_ESTABLISHED、producer_authenticated=false、runtime_admissionNOT_EVALUATED及全部neural/RNG/flags、IO11/observer、旧身份/资源、v79/v83 STOP、v92–v103未知/claim计数原样继承，不以后续源码成功回填。

878条继承绑定（822+56，重复保留）及新PDF/14页渲染/六官方blob核验。模型/数组/AD/模拟/随机draw/更新/远端调用0，研究计算、实验准备、LAN传输各0秒；文献下载准备1.8369758999999999秒，渲染6.7860684秒单列。连接器获取、读图/手工推导/写回非零但未完整仪表化，不宣称总成本已量清。一次GBK打印Unicode失败后改UTF8，仅文档读取；无科学进程/指标重算。原3小时预算不续用，不提交/推送Git，不操作其它服务器。

**唯一下一 ONE_NATIVE_ANGULAR_JERK_FRAME_INTERPRETATION_SCREEN**：转向与抖动解释直接相关的独立源/手工问题。冻结native及现有评分中“相邻局部SO(3) Log再作未输运差分”的确切定义，推导它与空间旋转jerk/手部位置jerk的关系及有限步长边界，检验“较高该角jerk必然代表同等空间抖动”的强说法。旧记录已有非协变标注，本轮仅完成有界排重，未将其当新发现；下一不得重做旧指标、改gate/损失/推理，或把坐标解释误当实际E9根因。只一次完整source/manual判决，无模型/数组/AD/远端/实现/训练/新预算或接口准备，active_run=false。
