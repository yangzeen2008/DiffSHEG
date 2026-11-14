# C-010 v116：GT 自匹配不是原完整成本的自动可行参照

2026-11-10。完成 [v115](2026-11-10-c010-results-discussion-draft-v115.md) 唯一后续 ONE_CURRENT_GATE_TARGET_FEASIBILITY_SCOPE_REVIEW，限现有源码、合法记录与手工推导，无模型或新数值测量。

**本轮判决：H_GT_MATCH_AND_FIVE_CORES_IMPLY_ALL_COSTS=false（实数参考反例）。** 原完整成本中有15个预测自身最大相邻角度，它们不是GT误差；即使完整GT自匹配并满足五核心，也可能被这些成本拒绝。没有证明当前五源的GT真的违反它们，也没有证明原完整可行域为空。v115两项池化jerk兼容性结果仍成立。

## 1. 排重和当前实际门的身份

不重算[当前I/AT导数能量归因](2026-11-08-c010-i-at-derivative-energy-attribution.md)的2160单元，不重做[相邻角度—幅度必要界](2026-11-08-c010-adjacent-angle-amplitude-bound.md)。后者已在全部140范围未发现单独的幅度可达性阻碍；那是必要界/单范围构造，不是完整GT轨迹满足全部逐例成本的证明。本轮问的是目标自匹配能否自动构成**原完整门**的可行参照，问题不同。

实际I/AT消费者链为 `assets/c010_current_complete_metrics_decision_once_v1.py` 的原Consumer适配 → `assets/consume_c010_auxiliary_bundle_quality_v1.py` → `utils/c010_auxiliary_bundle_quality_v1.py:evaluate`。原适配只改变输入/输出拥有权表达式并加角色监控，保留判据；本轮绑定原definition的consumer/source SHA与继承的Q源码SHA，不执行消费者。

Q导入旧 `c010_es_control_evaluation._core` 的五个收益公式，但使用自己的 `_physical_costs`，**没有使用旧 `_costs` 的 `protected_values_equal`**。`STRUCTURE='NOT_APPLICABLE_FULL_NETWORK_PHYSICAL_COMPARISON_ONLY'`，旧168维head结构保护不适用于当前全网络I/AT，不会被伪装成true。这已经由[11月2日语义检查](2026-11-02-c010-auxiliary-bundle-quality-semantics-pass.md)确认，本轮只是将既有边界接回v115的问题，不称新发现。

因此“保护全部表情/姿态/手部成本”是当前实际要求；“非双臂168维逐值完全不变”是旧特定head干预的附加结构约束。二者不能互换。本次没有给I/AT新增约束或改门。

## 2. 289个成本的完整语义闭包

按原字段构造式手工计数，单例成本为：

| 字段族 | 数目 | 定义与完整GT自匹配的实数值 |
|---|---:|---|
| native173 component_mse | 96 | G四阶×三支持×五组，加E四阶×三支持×三组；同目标误差为0 |
| native173 max_adjacent_angle_radians | 15 | 三支持×五G组；**预测自身角度**，自匹配后等于GT最大角度，一般非0 |
| native173 face_range_absolute_error | 6 | 三组×min/max的绝对GT误差；自匹配为0 |
| native173 amplitude_absolute_error | 56 | full及六block×五G/三E组的GT幅度差；自匹配为0 |
| segment_errors | 64 | G/E四阶×first/later两段×各自分组；自匹配为0 |
| world_hand_errors | 52 | 两手的三支持位置/速度/加速度/jerk误差及七范围两类幅度误差；同骨架/归一化/FK下自匹配为0 |

共173+64+52=289，其中274是上述同目标非负误差，15是原始相邻角度成本。72个self_motion字段参与身份与收益公式，不另加入289成本；不能把它们漏计为缺失，也不能与289重复相加。

直接来源：`assets/experimental_rollout_pair_quality_v1.py:profile` 对 `metrics['max_adjacent_angle_radians']['prediction']` 原样展平；其它范围/幅度取abs(pred−target)。`utils/rollout_objectives.py:compute_rollout_objectives` 由角速度范数×dt分别生成prediction/target的相邻角度；当前成本取前者。Q的 `_physical_costs` 对三个profile逐项比较 `b>a` 即退化，不让其它改善平均掉它。

这15项仍是原门，应保留。它们可限制不正常的大角度跳跃，也可能排除相邻角度比E9大的参考动作；本轮只证明后一种逻辑可能性，不主张更改它们或认定当前E9/GT存在此冲突。

## 3. 有条件的完整GT参照定理，及其不能省略的前提

设每个既定例c、支持r、G组g上的GT最大相邻主值角为M_T(c,r,g)，原E9为M_B(c,r,g)。在完全相同目标、物理归一化、骨架、支持集和有限非负指标的**精确实数测量函数**下，令完整预测X=T，则274项误差为0，故物理成本无退化当且仅当：

    对全部c,r,g，M_T(c,r,g) ≤ M_B(c,r,g)。

五核心还需两个原池化自身jerk的5%条件以及原combined pose基线>0；幅度绝对误差自匹配为0，原公式允许零幅度误差基线保持。v115只实测复用了两个jerk谓词，并未提供全部GT最大角度不等式的见证。这解释了为何两个均值通过不能补成2890逐例成本通过。

该定理只描述输出测量的可行性，**不认证训练/部署可达性、完整Consumer身份/运行准入或浮点评分的逐位零误差**。原Consumer只接受已声明的三轨/三十记录，不能给GT伪造生成回执/新轨或producer认证。原pose和jerk严格正基线规则也没有删去。

已有原metric-only导出仅保存预测max-adjacent成本及GT导数能量，没有在该字段保存GT最大值。原compute内部算过target最大值不等于它在声明的交付JSON里可读；[旧schema审查](2026-11-08-c010-half-switch-amplitude-schema-and-cold-window-result.md)已经说明中间统计与持久字段的区别。这里没有搜索所有路径或证明整份指标在所有可能世界都不可反演，仅拒绝把GT均方能量直接当GT最大值。当前150个不等式的真假仍未认证。

## 4. 满足五核心但违反成本的源匹配手工反例

取60帧、dt=1/15；在左右臂各选择一个原组内关节，其余47关节/51表情通道固定。两侧均绕固定同一局部轴，选0<a<π/120，令参考E9型轨迹和目标轨迹的角为：

    B_t=(a/2)(−1)^t，T_t=2at，t=0,...,59。

这是参考数学轨迹，不是实际E9/GT数据、采样结果或可部署方案。所有相邻相对角及所用主值坐标避开分支边界；同轴下原body-log导数退化为标量差分。B的相邻角为a，T的相邻角为2a；B的三阶差分幅值为4a/dt³而T为0，原seam/interior支撑内均如此。

让候选完整匹配T，则左右臂自身jerk都从正值降至0，左右full幅度误差和combined pose误差都降至0，五核心全部成立；其他GT误差亦为0。但任一变化臂的最大相邻角从a升到2a，原逐项成本立即REGRESSION_STOP。对同类有限例池化不改变这一反证；未生成合成合法面板或执行评分器。

所以“完整目标自匹配且五核心满足”不足以推出全部成本满足。这不是原门自相矛盾的证明，更不说明真实GT均不可达、没有其它满足门的轨迹、该面板已存在冲突，或目标动作优于所有语音对应的合法动作。这里也没有把低jerk当自然度。

## 5. 双臂限定修正与保护通道的不同对象

若另考虑旧168维逐值保护的双臂输出干预，完整GT自匹配首先要求GT在所有被保护坐标上与原输出相同；否则完整GT根本不属于该干预集合。这是集合前提，不是当前全网络I/AT的额外门。

只把双臂局部角改成GT、其余沿用B，虽可使本组局部pose/幅度匹配，却不保证G/all、世界手部或全部相关成本不变。原组all含47关节，汇入已改双臂；原FK为 world_i=world_parent·local_i、p_i=p_parent+world_parent·offset_i，祖先旋转会改变腕部位置。保留局部手指角不等于保留世界手指/腕部运动；只对齐局部双臂而保留未对齐的spine/祖先也不保证世界腕部匹配目标。完整X=T在同FK下才有上节的零误差性质。

这仅给精确的依赖/集合边界，未测任一实际修正，也不重开旧GT开关、腕部锚定、投影、平滑、幅度增益或只改输出的关闭路线。

## 收束、证据边界与唯一下一步

本轮减少的不确定性是：把“GT两个池化jerk满足”扩写为“GT必然通过完整门”的推理被反驳；完整GT参照缺少的恰是原15类逐例最大角度前提，并分清旧head结构保护与当前全网络物理保护。实际该面板是否违反这些不等式仍未知。

继承1575条绑定（1435+140，重复顺序保留）；直接父发布/报告和本轮源码/记录SHA核验，不遍历旧封存科学载荷。旧I/AT各755、v5退化1115/1039/1268、六比较17340 costs/30core、全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false，所有姿态/幅度/表情/world-hand收益退化、原九项及192分母完整保持。自然度/协调、原neural最终RNG/flags、IO11/observer、新平台helper native exit null及旧unknown计数不填补。

0研究计算、模型、数组/GT/权重、AD/更新、消费者/新producer、远端命令和新预算；本机源码/AST/SHA/手工证明与写回非零，完整wall未计量。v115关闭的增益探针不重启。默认推理、用户代码、旧STOP/claim/SHA和Git保持。本轮没有新的动作收益或质量退化实测。证据：[终态](../../logs/c010_target_reference_feasibility_source_JSON_20261110_v1/final_state.json)。

**唯一下一 ONE_CURRENT_GT_ADJACENCY_COST_COMPATIBILITY_CERTIFICATE_OR_CLOSE**：围绕当前面板全部原GT最大相邻角与E9成本是否兼容，一次闭合证据单元。优先查声明的合法持久统计，不能拿能量或旧幅度必要界冒充最大值；有直接见证即复用。若必须新取值，须在同一单元完整冻结原来源/目标/定义、全部支持/分组、全量正反结果、原质量代价、独立时间资源与STOP/退出条件，现有授权内可行才一次有界CPU取值；不生成模型输出、不建GT Consumer身份、不重复全评分或复活cache修复。没有合法闭包就明确关闭该证据单元，转独立机制问题，不拆准备版本。本轮未签发新数值预算、没有运行或准备队列。
