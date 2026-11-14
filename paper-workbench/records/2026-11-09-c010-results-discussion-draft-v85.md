# C-010 结果与讨论 v85：相同配对标签是否足以认证条件不变性

日期：2026-11-09。承接[v84](2026-11-09-c010-results-discussion-draft-v84.md)的唯一单元。证据为冻结源与手工条件风险推导；没有数值实验、研究数组、模型/权重、AD、远端或新预算。

## 结论与减少的不确定性

**同一G标签可被复用于两份E条件，不推出原生或增强分布下的最优G接收器应逐点不变。** 配对构造合法、条件目标law不变、最优输出不变是三个不同命题。给出了保留有用E信号的nuisance充分条件、正例，以及保留完整X_G且保留原九项目标的反例。因此不能用“标签没换”认证E扰动，也不能把低条件响应当作没有丢失协调信号。

保留的可证伪假说是：若实际E条件存在足够的信号统计量T，且候选扰动只改变T之外的条件无关坐标，那么一致性可以与原风险兼容。**实际51维E9尚未认证这样的T；不据此选择sigma、teacher或重开v79/v83实现。** 本轮没有发现动作质量改进，亦没有声称反例已解释真实抖动发生率。

## 1. 冻结桥、实际信息与原九项

以B=KU+PY记训练干净端点（K为已知mask，P=I−K，U为提供的上下文），X=(1−t)B+tZ，V=Z−B；固定同一实数0<t<1，则B_G=X_G−tV_G。G读取native detached E endpoint C，已知位置恢复提供U。E producer参数固定，研究G receiver的最佳响应，不是联合参数优化。源码把t缩放1000再回传的FP32差异仍未认证；下文是共同t的实数命题。

S只收纳G实际可见且不含C的信息：完整X_G，实际直通/共享音频及私有音频输入、person/time/位置、mask/length和被mask的提供前缀。**不把自由GT、X_E或E field额外塞进S**；自由GT虽在y字典内，prefix context源码以mask清零，不能当接收器信息。语义或其它数据权重若非网络可见，应放入目标变量𝒴=(V_G,sem,其它隐藏loss权重)。

在S固定时，V_G确定B_G。保留𝒴的条件联合law足以保留每一个G动作对应的原G风险函数。原九项仍为FM1000、G vel1000/tail250/acc500/jerk100、E vel1000/acc500/jerk100、semantic Huber100；FM/Huber的通道分母192不改。E-only三时间项以及FM/Huber的E部分对固定producer的G动作是加法常数，不是删项；G四时间项仍是原旋转/尾部函数。一般不能把完整原目标的Bayes解直接替成FM条件均值。

源绑定见[source_certificate](../../logs/c010_joint_bridge_target_preserving_consistency_JSON_20261109_v1/source_certificate.json)：flow_matching训练88–160；Transformer prefix context580–585、joint748–829；Trainer343–507、782–806、870–889；weighted_prediction_mse39–48、tail140–169。均为已冻结快照，未宣称当前用户工作区源码等同。

## 2. 配对标签与条件目标的混合

令C′~Q(·|S,C)，Q只使用可见信息和独立外部随机数，不读取隐藏标签，则𝒴 ⟂ C′ | (S,C)。把同一实现的V_G赋给两view是合法的增强样本构造，但

P_aug(𝒴|s,c′) = ∫ P(𝒴|s,c) P(C∈dc|s,C′=c′)。

这是旧条件目标law的后验混合，既不自动等于native在c′的law，也不要求原c与c′具有相同最优动作。真实标签被保留不等于条件信息被保留。

## 3. 一个保留信号的充分条件

存在可测T_s，使𝒴 ⟂ C | (S,T_s(C))；Q满足T_s(C′)=T_s(C)几乎处处；native/aug支撑相容（或显式指定新支撑law扩展）；S、mask、目标、语义权重和原loss均保持。这时混合中的每一项都是同一个law 𝒦(·|s,T_s(c′))，因此native/aug的G风险对每个候选动作一致。

若存在可测Bayes选择器，可选g*(s,T_s(C))这一不变代表；若最小值唯一，则最优动作几乎处处不变。非唯一时不能说每个最优选择器都必须不变。这是强充分条件，不是特定九项具有同一argmin的必要条件；只保存均值一般不足以认证Huber、角度、top-k等原风险。它也没有证明有限Transformer能表示T、SGD能学到、实际扰动不压信号或完整动作受益。

## 4. 正例与反例：完整X_G、同标签、原九项

以下是合法Gaussian桥输入law的手工构造，**不是实际BEAT数据law、不是known20实测case，也没有构造/执行E9网络权重**。明确选冻结训练允许的无前缀分支K=0（配置unconditional probability .2），固定音频/H/person/sem、34帧全有效。一般充分条件适用任意固定已知前缀，但此处静态全九项反例仅用无前缀分支。

设ℓ=1−t，b~N(0,τ²)，τ²>0；G一个坐标的34帧干净值都等于b，其余G坐标干净值0。E的一个信号坐标干净值b，其余E坐标干净值0。各Z互相独立且独立于b。取数学producer F_E=0，native C=X_E。信号c=ℓb+tZ_E；独立nuisance坐标ν=tZ_N。G完整观测g_i=ℓb+tZ_Gi及全部其它G坐标；后者只有独立噪声，不隐去有信息的X_G。

记N=34，有

v_g=(τ⁻²+Nℓ²/t²)⁻¹，m_g=v_gℓΣ_i g_i/t²；μ=ℓm_g，q=t²+ℓ²v_g，k=ℓv_g/q>0。

b|(g,c)为Gaussian，均值m=m_g+k(c−μ)，方差v_g t²/q。只扰动ν→ν+η、保持c（η独立有界），则T(C)=c保留完整目标law，最佳接收器无需理会ν，但仍响应c。

为证明这属于完整原九项，而非用FM替换原目标，把G动作写成预测干净端点a_i=g_i−tf_i。FM条件平方唯一最小于a_i=m；semantic Huber对称凸，Gaussian后验也最小于m（w=1+sem取固定正数）。a_i=m跨34帧静态，其余G端点0；真值b亦跨帧静态。经过任何固定AA mean/std，预测/真值各自旋转静止，所以G vel/tail/acc/jerk全部恰为0这一非负全局最小值。E-only项不受G动作影响。因此G完整原风险唯一最优为

f*_i(g,c)=(g_i−m)/t，∂f*_i/∂c=−k/t≠0。

正例说明**不变于nuisance可以同时保留有用E依赖**，不需要忽略全部E。

现在改扰动信号c′=c+η，η等概率±d、d>0且有界，继续复用同一b、Z_G，故配对V_G标签完全相同。native最佳响应却有

f*(g,c+d)−f*(g,c−d)=−2kd/t≠0。

而增强条件law也改变。令u=c′−μ，则E[η|g,c′]=d tanh(du/q)，

m_aug=E[b|g,c′]=m_g+k[u−d tanh(du/q)]。

这是两Gaussian混合，一般不等于native的m_g+ku，也不一般对称。**不能把完整九项增强最优解直接叫作m_aug**：Huber的中心可与均值不同。

仍可证明增强的完整九项最优解非逐对不变。设h_δ(r)=δ smooth_l1(r/δ)，δ=.1，其导数绝对值≤1。所有帧共有的标量条件风险为

R(a)=A E[(a−b)²|g,c′]+B E[h_δ(w(a−b))|g,c′]，A=1000/(192t²)>0，B=100/192。

每帧的相同强凸风险有唯一最小a*；把它跨帧重复使四个G时间项为0，其余坐标取0，因而达到完整G相关风险的全局最小。由一阶条件，|a*−m_aug|≤Bw/(2A)，从而

|a*−(m_g+ku)| ≤ kd+Bw/(2A)。

若所有正负配对都应相等，a*(u)必须为2d周期（至少几乎处处）；沿u+2jd，上式却迫使a*线性增长，矛盾。几乎处处情形取可数平移全测集的交集同样成立。由此，同标签配对也不保证**增强分布自身**的完整九项最佳接收器逐对不变。未运行任何随机采样、矩阵或模型计算。

## 5. 收益、退化、适用范围及全部代价

| 项目 | 本轮可支持的结论 | 保持未知/代价 |
|---|---|---|
| 信号保留 | 认证T的nuisance扰动有风险兼容的正例 | 当前E9/51维T没有证据；v82 index0方向没有因此获认证 |
| 条件一致性 | 强制信息坐标不变可与唯一原风险最优冲突 | 实际损伤幅度/出现频率未测；没有声称实际协调机制已识别 |
| 姿态、幅度、表情 | 无质量观测，静态数学law只用来辨别条件信息 | 不是实际运动/完整rollout或人体合法性证据 |
| 自然度、协调 | NOT_MEASURED / NOT_ESTABLISHED | 无人工/协调新测量；低响应不等于协调保留 |
| 研究/传输/准备 | 研究计算0、LAN传输0、实验准备0；没有模型/数组/AD/forward/更新 | 本机源/文档协调非零，整轮墙钟未全程计时；不从旧实验预算抵扣 |
| 未来完整成本 | 原九项/192分母、额外view与全部E/G/shared/private-audio调用均须保持可核算 | 参数/teacher、EMA/BN/buffer、RNG、内存/FLOPs、IO、运输准备、延迟均未获得免费假设 |

I/AT各755更新、v5回退1115/1039/1268、六比较17340代价/30核心及全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原neural最终RNG/flags、IO11/observer UNKNOWN，旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED；v79实际Python/helper native退出与quota UNKNOWN；v83准备超限与本机static helper身份/RSS/IO未知保持。没有改旧计数、STOP、claim、SHA或null。

判决：**LABEL_PAIRING_INSUFFICIENT_NUISANCE_CRITERION_RETAINED_NO_IMPLEMENTATION_ADMISSION**。这关闭“只因同标签就直接施加跨条件相等”的论证，保留有条件的nuisance研究；不是永久禁训。v79/v83冻结代码、缺门与STOP不修复/补plan/重试/v2/regrant。348条前继绑定（含重复）完整逐字节核验，所有旧稿保留。

## 唯一下一步

**ONE_NOISE_LEVEL_G_RECEIVER_CONDITIONAL_RISK_COMPATIBILITY_REVIEW**：只用冻结源和手工风险分析，判断显式“额外E条件噪声级s”能否让接收器同时表示native s=0与s>0各自原九项最优风险，避免错误要求跨级输出相等。s不是flow time t，不是隐藏噪声实现；native s=0仍是当前预测E，不是oracle E，且native分支训练概率须正。区分无限制条件函数与有限共享Transformer，列充分条件/反例和全部质量/成本边界。不选sigma/teacher，不实现/启动或追加预算，不重复旧残差law、donor或Hessian单元。

证据入口：[final_state](../../logs/c010_joint_bridge_target_preserving_consistency_JSON_20261109_v1/final_state.json)、[criterion](../../logs/c010_joint_bridge_target_preserving_consistency_JSON_20261109_v1/conditional_nuisance_criterion.json)、[hand_counterexample](../../logs/c010_joint_bridge_target_preserving_consistency_JSON_20261109_v1/hand_counterexample.json)、[quality_cost](../../logs/c010_joint_bridge_target_preserving_consistency_JSON_20261109_v1/quality_cost_and_boundaries.json)、[next](../../logs/c010_joint_bridge_target_preserving_consistency_JSON_20261109_v1/next_single_unit.json)。
