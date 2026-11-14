# C-010 结果与讨论 v102：完整组装物理量、梯度目标与质量门的身份

2026-11-09。完成 ONE_NATIVE_ASSEMBLED_PHYSICAL_OBJECTIVE_GRADIENT_TARGET_SCREEN，接续[v101](2026-11-09-c010-results-discussion-draft-v101.md)。[证据入口](../../logs/c010_assembled_physical_objective_gradient_target_JSON_20261109_v1/final_state.json)、[17份固定源码](../../logs/c010_assembled_physical_objective_gradient_target_JSON_20261109_v1/source_certificate.json)、[目标分类](../../logs/c010_assembled_physical_objective_gradient_target_JSON_20261109_v1/objective_taxonomy.json)、[完整判决](../../logs/c010_assembled_physical_objective_gradient_target_JSON_20261109_v1/implementation_decision.json)。本轮只有源码/元数据与已有记录核验、手工分析，未生成、评分、反传或训练。

## 本轮结论与实现判决

**现成八项终点张量损失存在，但不等于全部289项逐例物理成本、五核心收益门或总体动作分布目标；原评分器返回的JSON也不是可微目标。当前不新增目标实现、不移植reward训练，先复用并核清已有完整采样梯度证据。** 这是复用和证据覆盖判决，不是因缺少“万能标量”而永久否决任何研究。多个可微约束可以联合研究，但没有固定权重的下降就能保证全部坐标不退化的来源证书。

本轮还发现已完成的[原完整冷四窗实时目标加权参考](2026-10-14-true-full-cold-live-weighted-reference.md)。它报告真实E9、完整60帧/历史链、float64实时八项目标的联合与分项全参数比较通过；原float32门0/2和质量NOT_EVALUATED同时保留。**v101的UNKNOWN须理解为当前父点/精度/目标/完整质量与资源尚未认证，不能扩写成“本仓库从未做过完整采样反传”。** 这里引用旧记录，不读取封存数组、不补跑旧试验，也不回填I/AT原neural最后RNG/flags。

## 1. 实际值链：四窗提交、物理还原、配对评分、再作判决

固定生成源 `utils/c010_auxiliary_bundle_real_backend_v1.py:326–390`：四个34×192窗，首窗提交0:30、后三窗各20:30；下一窗完整192维context取前窗10:30。原cold/self-history RK4-50每窗200联合场调用，故每条60帧前向800；这是代码基数及旧已观测生成计数，不是本轮执行。前视30:34既不直接提交，也不作为下一历史，但仍可经窗内模型依赖影响提交值，不能在图中随意删掉。代码有torch.no_grad、pred.detach().clone、CPU/NumPy捕获，不携带后续评分图。

`_scoring_bundles`在all30 barrier之后才装配同source/seed配对GT与统计。`c010_arm_screen_metrics.produce:158–239`要求60×192、aa_mean/std和face_mean/std、源骨架，并将GT摘要与统计/骨架一起绑定。以CPU float64计算诊断不等于FP64模型推理或FP32训练重放。读取这些源码没有打开任何NPZ/LMDB或原动作。

物理还原为47个axis-angle经SO(3)矩阵和51个raw face系数：G的std使用max(std,0.01)，face使用其原正std；固定标签/统计detach本身合理，不应让标签接受梯度。不能把unit-std上的误差或未验证std²乘子当物理修复。

判决源经固定consumer进入 `c010_auxiliary_bundle_quality_v1.evaluate`，不是直接输出质量PASS。17份本轮读取源均匹配原definition、准备模板或其FROZEN_RULES/FROZEN_MATH SHA。第一次快照因主definition没有自列quality evaluator的pin而停止；后来从既有准备模板取得同一已冻结pin，逐字节续接先前6份快照。没有修改任何科学源、降低SHA门或覆盖用户改动。

## 2. 各类量的目标含义与导数边界

| 量与源码入口 | 值的定义/支持 | 导数与用途判决 |
|---|---|---|
| 八项配对终点分量；`rollout_objectives.py:174–256` | G pose=Log(RpᵀRt)的平方向量范数；G velocity为相邻SO(3)主Log/dt，再差分得acc/jerk；E为raw系数及1/2/3阶差分误差。dt=1/15；完整/接缝/段内，分组另报 | 已有独立loss/group_losses张量，没有任意总和。常规区域可微；主Log在π有分支，不称全局光滑或协变角加速度。保留native C.detach等约定后，还不能称采样数值映射的全值导数。 |
| 自身活动72字段；`c010_arm_screen_metrics.py:194–203` | 预测/GT各自的velocity/acc/jerk能量；五核心用两臂段内预测jerk的分层RMS | 降低预测自身jerk不等于降低对GT的jerk误差，也不保证幅度。它不是全部289成本中另一份逐例误差；不得混淆prediction_energy与target_error。当前produce在no_grad内转float，不能从JSON反传。 |
| native173中的幅度 | `rollout_objectives._amplitude`使用全部有序/含自身时间对SO(3)距离RMS；face为同时间块中心化系数RMS。10帧块及完整60帧，profile再取预测与GT的绝对差 | 是每条序列内活动幅度，不是跨生成seed的条件分布方差。当前no_grad/float路径不提供梯度；数学重写需保留全部时间对、单位、std和归一化。abs在相等、RMS在零等处不能直接假定普通导数；不得默加epsilon并声称值相同。 |
| native173其余极值/误差与64分段 | 全段/接缝/段内八分量MSE、相邻角最大值、face min/max范围误差；分段按导数终点归属，later30:60保留跨30的完整stencil | MSE内核可复用；max/min/ties与abs分支需明确导数语义。不能在30处重新差分而漏接缝，也不能把min/max光滑替代看成原门。 |
| world-hand52；`c010_arm_screen_metrics._world_errors` | 固定零root/未建模旋转为identity，骨架offset厘米转米的FK；手部位置RMS误差、速度/加速度/jerk的RMS绝对GT误差、unique-unordered无自身时间对RMS/max幅度误差 | 当前NumPy/SciPy/float不携带参数梯度。FK值在常规旋转区域可有可微实现，但本轮不造第二套；需先验证完全同值/坐标/单位/支持。它不覆盖手指landmarks、orientation、contact或真实root，不能当完整自然度/协调教师。 |
| 五核心聚合与全部逐例成本 | `_core`先seed内/source间等权，RMS先池能量后开方，幅度误差算术均值；两臂jerk、两臂幅度、双臂pose各原5%门；`_physical_costs`逐例逐坐标candidate>baseline即回归 | 五核心聚合不是逐例约束。173 native+64分段+52 world=289，10例2890，重叠非独立。布尔门在不越边界的邻域为常数，边界不连续；对bool/退化计数做普通梯度没有有效纠错信号。应保留原raw量和约束，不编造跨单位总分。 |
| 原bridge完整九项 | 训练Y/Z直桥field FM、x0_hat重建的G/E时序、tail及semantic Huber；原192分母/free-mask/known U | 不是把八个终点分量补一项就能相等；目标支撑、积分终点与label语义均不同。不能把Z−Y搬到访问状态，不能用新端点loss替换九项后冒称原配方。 |
| 条件分布/自然度/协调 | 配对单GT物理误差、两seed及上述有限panel | 没有完整条件分布识别或自然度/协调真值。已有ES/核/CRPS工作不重开；缺人评/独立协调证据不能以本轮代理命名补足。 |

表中“可微”仅限声明的实数函数及常规区域，不是actual backend有限差分/AD一致或当前E9方向通过。数学表达式、可微张量、实际完整参数梯度、动作联合收益是四层不同证据。

## 3. 两个必须保留的逻辑边界

**评分值、可微目标和准入布尔量不能互换。** 原函数已经清楚分开losses与metrics：`_amplitude`和极值在no_grad内，`_scalars`detach/cpu/float，profile做Python绝对差，FK走SciPy，consumer只读JSON。即使对原八个loss开图，也不会自然补出幅度、手部或bool门的导数。与此同时，原八项已有实现，不能把新增一份相同张量接口当本轮研究进展。

**逐例保护和总体分布正确性也不能互作必要条件。** [既有分布准入纠偏](2026-10-25-c010-distribution-admission-scope-correction.md)已经用正确分布反例说明，单次GT误差上升不单独否定适当总体目标；旧ES等也没有逐例保护保证。此次既不重做那些例子，也不凭本轮“没有通用逐例保证”宣布所有分布目标无效。实际I/AT完整门失败仍是负结果；一个单GT配对方向良好同样不能自称分布校准。

因此当前可检验的命题应限定为：固定真实父点、噪声/条件/历史/目标后，某个明确定义raw物理量的方向导数是否与相同前向值的有限变化一致，随后有限参数干预是否通过完整原门。它既不是训练指令，也没有本轮数值支持；原冻结gate和参考合法性仍须独立保留。

## 4. 收益、限制、完整代价和不实施判决

本轮减少了实际目标身份的不确定性：确认60帧ownership和source绑定；分开原九项/八项终点/72自身活动/289成本/五核心布尔门；确定哪一层已有张量、哪一层只有评分值；并发现旧完整实时目标梯度已经存在。没有新动作收益，适用范围是固定评价源及明确数学语义，不能分配FM抖动/幅度失配的实际主因。

**实现决定：NO_NEW_OBJECTIVE_OR_SAMPLER_IMPLEMENTATION_THIS_UNIT。** 不重复已有八项模块，不把JSON评分器自动转reward，不引任意新teacher/权重，不删原九项；全采样研究保留，但下一工作先整合旧真实梯度的覆盖和失败，避免重复实现已做的路径。此决定并非永久禁训，也不是重开旧实际失败路线。

原I/AT755/755、v5退化1115/1039/1268、6比较17340 costs/30cores、全部REGRESSION_STOP和H_P_DEFICIT_ONLY=false保持。FM1000，Gvel1000/tail250/acc500/jerk100，Evel1000/acc500/jerk100，semantic Huber100及192分母、mask、SO(3)/rawE、known U、RK4-50不动。原pose/幅度/表情/world-hand实测保留；本轮无新测量，naturalnessNOT_MEASURED、coordinationNOT_ESTABLISHED、producer_authenticated=false、runtime_admissionNOT_EVALUATED不变。

所有继承未知原样保留，包括原neural最终RNG/flags、IO11/observer、32MiB/180s/helper身份、v79退出资源、v83超时STOP、v92 r/h/组装质量、v93score及v94–v100条件/实际数值/相关性/资源未知、v101当前全值方向与资源未知。新发现旧工程证据不清除当前未知计数。v79/v83没有patch/plan/retry/v2/regrant；AR1/弱核/三角/BN/prefix、旧反馈/MotionCritic与已有ES等不重开。

739条继承绑定（668+71，保留重复）和本轮源/记录绑定逐字节核验；无模型/数组/AD/模拟/新质量统计/梯度/训练/远端调用，研究计算、实验准备、LAN传输各0秒。本地源码/文档检索、AST字面量核验、协调分析/写回非零，整轮wall未完整计量；无新文献下载/渲染。保留一次缺少自列pin的准备停止及修正来源、命令路径glob/括号错误和截断输出记录；均没有启动科学进程。没有新预算，原3小时余额不续用；未来资源仍计全前向/重算/反向/decoder或FK、四窗history、状态/RNG/BN/EMA、显存/RSS/参数/优化器/IO/时延与全部物理成本。

**唯一下一 ONE_EXISTING_FULL_SAMPLER_GRADIENT_EVIDENCE_RECONCILIATION**：仅按需读取既有合法记录/元数据，完整核对已完成的单窗50步、完整冷60帧/自身历史40帧、FP32/FP64实时目标与分项参考、资源及停止边界。给出“已覆盖/真实失败/仍缺”的证据矩阵，并选择一个真正未做的下一因果问题；不重跑研究、不读封存数组、不恢复旧budget/claim/STOP，不新增接口准备。active_run=false，无模型/数组/AD/远端/实现/训练/新预算。
