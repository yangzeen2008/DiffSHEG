# C-010 结果与讨论 v80：同case残差重放是原条件，置换不能只匹配边缘

2026-11-09，完成[v79](2026-11-09-c010-results-discussion-draft-v79.md)指定的独立识别审查。**H_SAME_CASE_FULL_REPLAY_NEW_CONDITION=false：正确保留provided prefix时，同case“干净E＋完整原生残差”在实数域就是现有G条件。跨case残差即使边缘law完全一致，也不保证恢复原生联合条件；一个手工反例可使训练平方场风险减半，却依赖部署时不可得的自由标签参与构造。** 不认证实际E9、原九项改善或动作质量。无载荷/模型/AD/模拟/远端/训练/新预算，v79 STOP保持。

## 原生路由与审查命题

冻结Flow先用B=KU+PY构桥，known K读取provided U，自由P读取训练Y；X=(1−t)B+tZ、V=Z−B。UniDiffuser用实际重构时间s把自由E变成X_E−sF_E，detach后以U替换known，再拼入G的音频条件；G的自由E训练条件已经是预测结果。MotionTransformer的prefix输入只暴露K内gt，不能把dict携带的自由标签当作网络已可见。三个原源码SHA与trainer/config再次核验，仅AST/文本，没有import原模块。[源证书](../../logs/c010_native_E_residual_replay_identifiability_JSON_20261109_v1/source_certificate.json)。

v77已给残差时间/条件歧义，本轮不重证它；新问题是拟议的重放操作是否构成区别于当前训练的新干预，及置换到底保留什么。

## 同case完整重放的恒等与边界

以下B、C、R均指E子空间，K/P同原mask。令C=KU+P(X_E−sF_E)、R=C−B，因此KR=0。保持当前模型、输入、t/s、mask、provided U和随机状态时，

**C_replay=KU+P(Y+R)=B+R=C。**

此式不需s=t，也不需E预测正确。不去掉原detach、数据B不带参数梯度时，相同图语义的C及原joint输出意味着原九项loss和梯度在理想实数运算下都相同。它不能作为新增鲁棒性训练的独立处理臂。不是说原总梯度对E为零：E自身原loss仍存在，共享音频也有原直接通路。

FP32的先减后加可能有舍入差异，本文未认证逐位同值、实际梯度或运行质量。旧参数/旧随机态/旧输入存下的R也不是同case当前R。若直接Y+R却不恢复known U，会改动原有context噪声；若去掉detach，则增加G通过E条件的反传路径，已经是另一种目标耦合，不能把收益归于残差值重放。[同case证明](../../logs/c010_native_E_residual_replay_identifiability_JSON_20261109_v1/same_case_equivalence.json)。

缩放族同样明确：C_lambda=KU+P(Y+lambda R)=(1−lambda)B+lambda C。lambda=1是上述恒等；其它lambda一般含自由标签B的显式成分。固定E实际可见S及模型/RNG时C=C(S)，故Cov(C_lambda|S)=(1−lambda)²Cov(PB|S)。这不代表训练时用标签条件一律违规，而说明它是不同于原生预测条件的teacher-conditioning干预，不能免费当部署操作；没有新增允许推理读取自由GT。

## 边缘匹配仍可改变目标信息：含原G状态的手工反例

固定0<t<1、s=t、同mask、known U=0；音频/人物不提供自由标签信息。取一个自由E方向和G方向，其标签共用b=±a等概率，a>0。E/G独立高斯桥噪声给X_E=(1−t)b+tZ_E及X_G=(1−t)b+tZ_G。选仅依赖可见状态的E场F_E=X_E/t，于是native C=0、R=−b。它不偷用b；这是一般条件场反例，不宣称E9或当前架构精确实现它。其它通道与known可按固定原维度嵌入。

独立donor b′同分布，其R′=−b′与R的完整边缘law完全相同。同case b+R=0；跨case“clean b＋donor R′”却给C_tilde=b−b′，取0、+2a、−2a的概率分别1/2、1/4、1/4。native E[C·B_G]=0，置换后E[C_tilde·B_G]=a²。无需错误time、mask、speaker分层，就已改变联合law。

反例没有忽略G原有的噪声状态。令g包含全部native G可见X_G及其它恒定条件，q=Pr(b=a|g)；高斯桥在有限g处令0<q<1。原C=0时，对b的Bayes平方风险是4a²q(1−q)。新增C_tilde=±2a时b被确定；C_tilde=0概率1/2，且双方b的donor匹配概率同为1/2，因此后验q不变。条件平均剩余方差恰为2a²q(1−q)，是原来的一半。由于固定X_G下V_G=(X_G−b)/t，平方场风险也从4a²q(1−q)/t²变为2a²q(1−q)/t²。

**风险下降来自训练条件构造改变目标相关信息，不能据此称部署鲁棒性或E–G协调改善。** 这里只手工求理想平方风险，没有执行随机模拟、拟合接收器或计算原九项最优值。实际E9残差、donor独立性、参数漂移和有限网络行为均UNKNOWN。若改为在线native C加R′，得到−b′，与recipient b独立，已经不同于上述clean b加R′。相同“加残差”的名字不能合并这两种操作。[完整联合law反例](../../logs/c010_native_E_residual_replay_identifiability_JSON_20261109_v1/donor_joint_law_counterexample.json)。

## 收益、退化与全部质量/代价

本轮减少的是干预识别不确定性：同case完整重放没有新增条件值；缩放或donor替换会改变训练输入联合law，残差边缘、均值/方差或相同谱匹配均不足以认证原生条件匹配。这不证明所有增强无效，也不证明当前G存在上述标签利用或抖动根因。保留v76“有界扰动当前预测自由E条件”的研究假说，但未选sigma、方向、噪声级接口或训练方案。

原FM1000、gesture vel1000/tail250/acc500/jerk100、expression vel1000/acc500/jerk100、x0 Huber100及sem、mask、192通道分母、AA/face统计全部保持。完全同值/同graph的重放不会改这九项；donor反例只说明平方场项可能显得更容易，不给其余八项或原总目标改进结论。姿态、物理幅度、表情、协调、自然度及完整rollout质量没有新观测。

同case重放至少引入残差减/加及材料化，除非直接消除为原C；不减少原E/shared/HubERT/G调用。donor bank需数据来源、E构造、time/mask/clip依赖、存储IO与参数漂移后重建，不能免费使用v79——v79没有产出任何R。在线native C+eta还需合法扰动支撑、幅度/RNG与可能的噪声级输入/学习成本；不是本轮已准入实现。没有实测FLOPs、RSS、时间、NFE或质量收益。[完整质量和成本判决](../../logs/c010_native_E_residual_replay_identifiability_JSON_20261109_v1/quality_cost_verdict.json)。

I/AT各755更新、v5回退1115/1039/1268、六比较17340成本/30核心、全部REGRESSION_STOP与H_P_DEFICIT_ONLY=false保持。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN、IO11/observer UNKNOWN、旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED以及v79真角色退出/总账UNKNOWN不改。前序294条源/文档/结构化绑定逐项复核，所有旧数据/权重/SHA/STOP/claim/null/未知保持；未读封存输出、未操作远端、未改默认推理/用户代码或提交推送Git。

唯一下一为**ONE_NATIVE_CONDITION_NOISE_OBJECTIVE_CURVATURE_IDENTIFIABILITY_REVIEW**：只读冻结原目标并手工检查“给当前预测自由E加独立零均值有界扰动，其期望训练目标变化必然是非负接收器敏感度惩罚”这一可证伪命题，明确预测误差/二阶曲率、angular/tail/Huber非光滑分支与余项条件。该审查决定剩余增强假说能否使用这一正则解释，不选sigma、不做AD/模拟/载荷/模型/远端/训练/新预算，不重开v79或旧I/AT/VJP路线。[唯一下一](../../logs/c010_native_E_residual_replay_identifiability_JSON_20261109_v1/next_single_unit.json)。
