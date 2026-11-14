# C-010 结果与讨论 v57：MotionSpaceFlow 注意力的原生证据、双边变更与迁移边界

2026-11-09，完成[v56](2026-11-09-c010-results-discussion-draft-v56.md)冻结的 MotionSpaceFlow 原文/源码筛查。**保留正结果：同一原生表示、s=5、endpoint prediction 下，作者报告了 causal/bidirectional 完整策略的匹配比较。新增限定：这个开关同时改变动作未来边与动作→更新文本反馈边，不能将效果单独归因于前者。当前 DiffSHEG 直接改 mask 不准入，也不重新准备已关闭的信息范围实验。**

本轮完成一项原始方法及因果分解分析，无模型、动作/GT数组、物理重测、训练、梯度、评分或远端研究。没有当前动作质量正/负观测。以前的I/AT负结果和讨论v5保持基线。

## 原始来源及核验范围

原文为[MotionSpaceFlow: Representation-Aware Flow Matching in Direct Motion Space，2609.34190v1](https://arxiv.org/html/2609.34190v1)，读取方法、Table3、配置附录及E.3/E.4。论文以作者报告为证据；未下载论文原字节，paper SHA保持 NOT_CAPTURED_HTML_WEB_READ。官方项目链接至[MSFlow源码](https://github.com/YU1ut/MSFlow/tree/df3e73c3088cf0d72dfe006bbf34928b27275ab9)。本轮固定提交 `df3e73c3088cf0d72dfe006bbf34928b27275ab9`，只取12份源码/配置/README文字；全部本地字节的Git blob SHA与官方身份吻合，另留SHA-256。没有执行外部代码、安装依赖、下载数据/模型或覆盖本项目代码。

[完整文件身份](../../logs/c010_motionspaceflow_attention_primary_JSON_20261109_v1/source_byte_verification_complete.json)及[来源/排重](../../logs/c010_motionspaceflow_attention_primary_JSON_20261109_v1/primary_reading_and_dedup.json)保留。来源固定不等于运行权重固定：论文C.1说明主263D评估EMA没有保留下不可变run/epoch标识，公开eval配置仍取latest；不能以本轮源码SHA认证结果权重、RNG或flags。

## 同一表示的正证据没有被抹掉

原文Table3的同表示注意力对照固定s=5和x-pred。263D的FID在C/B下为.046/.067；XYZ为1.563/.038，偏好反转。它是**作者报告的完整mask策略效应**，不能说所有差异都混在noise scale、endpoint prediction或空间投影中。我们未复现这些分数，也未独立绑定各消融的训练种子和EMA来源。[完整原生收益与退化](../../logs/c010_motionspaceflow_attention_primary_JSON_20261109_v1/native_gain_regression_and_cost.json)。

相反，跨表示的两个主模型不能当作纯mask对照。当前任务还包含表情、局部/整段幅度、SO(3)物理差分及逐例全部代价，原生检索/FID不能认证这些项。原文的source scale消融另有263D检索与matching退化；不把单项FID改善写成普遍支配。

## 固定源码中的两组边

[build_joint_attention_mask](https://github.com/YU1ut/MSFlow/blob/df3e73c3088cf0d72dfe006bbf34928b27275ab9/models/MMDiT.py#L308)与[joint attention/block](https://github.com/YU1ut/MSFlow/blob/df3e73c3088cf0d72dfe006bbf34928b27275ab9/models/modules.py#L129)给出下列读集合。箭头用“信息来源→接收query”解释，避免把text-query读motion误写成相反方向。

| 策略 | motion query i读取 | text query读取 |
|---|---|---|
| C，原生causal | motion 1:i及全部有效text | 仅text |
| B0，识别用中间对照 | 全部motion及text | 仅text |
| B，原生bidirectional | 全部motion及text | 全部motion及text |

C和B不仅改变motion→motion的未来边，也改变motion→text边。各block同时更新motion x和text y，更新后的text继续送往下一block。因此对j>i，**motion j的上一层表示→下一层text→再下一层motion i**是一条允许的结构路径。只给motion子矩阵加三角mask、同时放任text读全motion，不能获得前缀自治。该路径表示“可能传递”，不等于实际权重下影响非零或误差份额；本轮没有求神经Jacobian。

B0是一个明确可证伪的概念对照：C/B0只改变“feedback关闭时”的motion未来边；B0/B只改变“motion双向时”的text反馈。两段差异是按指定顺序的条件效应，不是顺序无关主效应，也不证明无交互。若只比较原生C/B，结论仍限于整套策略。

假如以后真做这类研究，须固定原生表示与gauge/归一化、样本曝光、源draw/time、目标/全部损失、输入输出投影/core、初始化/优化/训练seed政策、求解器/CFG/EMA选择/长度mask，且不同时启用空间投影。**本页没有选择样本数、更新步数、预算或runner，三图只是识别结构，绝不是已冻结的可执行实验合同。** [边及识别证书](../../logs/c010_motionspaceflow_attention_primary_JSON_20261109_v1/attention_edge_and_identifying_contrast.json)。

## 可逆表示不等于相同加噪实验

下列是本轮人工推导，未新造Gaussian toy或研究数组。先取真正的位移序列d，给定anchor a，令：

```text
p_i = a + Σ_(r≤i) d_r
d_1 = p_1 − a,  d_i = p_i − p_(i−1)
```

对固定已知a，同长度prefix之间是双射；干净数据的prefix信息并未凭“积分”自动变多。若a未知，则必须保留它作为状态/外部条件，不能默默去掉。

然而加噪law也必须一起推送。设S为累计和线性映射，在d中选独立源协方差s²I，映到p后的源协方差是s²SSᵀ。若在p中重新选s²I，已经不是同一个带噪观测实验。反向对独立position source作差，得到s²DDᵀ，也不是iid increment source。固定anchor的仿射项须按同一bridge变换保留；这里的协方差式不把anchor当作零源均值。于是“可逆干净表示下suffix的Bayes作用不同”必须先说清各自加噪law与预测对象，不能归为无损换坐标的纯收益。

实际HumanML3D263→XYZ66更不是上述简单双射：263混合root变化、相对位置、旋转、速度、接触；只保留关节XYZ不能恢复全部旋转/接触通道。[root恢复源码](https://github.com/YU1ut/MSFlow/blob/df3e73c3088cf0d72dfe006bbf34928b27275ab9/utils/motion_process.py#L129)还明确从零yaw、零平面位置开始，对错位一帧的root速度累计，height另读。不能把这种规范化gauge当成任意世界anchor。

源码的263 Linear输入/输出与XYZ Conv2d空间patch/解码也不同。两者core宽度接近不等于跨表示具有完全相同函数类/参数量。**同表示mask对照避开这些跨表示混杂，因此保留；跨表示表述受到限制。** [表示/源law证书](../../logs/c010_motionspaceflow_attention_primary_JSON_20261109_v1/representation_and_source_certificate.json)。本推导不提出新相关噪声、归一化、anchor或增益修法，旧路线保持关闭。

## 前缀自治不是物理平滑或更好动作

原文E.3/E.4把Bayes信息范围与有限网络归纳偏好分开，并在适定性前提下证明causal场的prefix不受source suffix扰动影响；它没有保证更低数值误差或更好动作。对本任务还须明确：

- 自治描述物理帧之间的依赖结构。ODE中的生成时间与物理动画帧时间不同；它不约束物理速度、加速度或jerk。
- 所有帧同时初始化并随每个ODE步更新，causal attention不是逐帧自回归部署。
- 去掉suffix信息会改变可估计函数类；同参数量不消除这种差别。当前原九项还包含非单一二次风险，不能套用endpoint Bayes均值作全部目标质量证书。
- source suffix不影响prefix，只排除一条传播路径；prefix内部自身高频、少动/过幅、相位错配与E/G失协调均可继续存在。

公开训练YAML的sampler为euler；**正式eval YAML明确是myheun2、sigma_min=.01**，与训练.05分别记录，不能误报“论文和代码采样矛盾”。transport的50个保存时间点对应48次中间Heun更新加最后Euler，静态计数97次drift调用；CFG另有conditional/null双分支批。这个数不是实测GPU时延、内存或能耗，更不证明比当前RK4更便宜。默认源码没有被我们执行。

## 与当前工作的排重及决定

原[信息范围判决](2026-11-09-c010-information-aperture-design-verdict.md)已经完成：隐藏prefix中继、E→G信息通路、外部音频C与当前自由X的区别、线性attention的mask接口与函数类边界都已说明。MotionSpaceFlow的text中继是本轮外部方法里的具体结构，不是重新发现当前相同问题的新实测反证。不能因为新论文名字，重开旧full60/mask/BN/反向E–G路线。

当前决定为 **NOT_ADMITTED_DIRECT_MASK_TRANSFER**。原因是尚未有当前物理纠错方向和联合质量直接证据；并非否认原生匹配比较，也并非永久禁止架构/训练。没有给旧权重切mask、复制外部模型、添加latent/教师、改noise或删原loss的准备队列。

本轮具体减少四项不确定性：原生是否存在同表示匹配证据（有）；其干预是否只有时间边（否）；表示与iid噪声是否可当同一观测实验（不能）；当前是否值得再开同类mask准备（没有新的直接反证，否）。剩余未知是两组边各自贡献、实际当前根因/份额、联合修法及完整资源品质表现。

I/AT各755更新、v5三比较1115/1039/1268回退、六比较17340成本/30核心及全部REGRESSION_STOP继续有效；H_P_DEFICIT_ONLY=false。自然度NOT_MEASURED、协调NOT_ESTABLISHED，原neural最终RNG/flags UNKNOWN、IO11/observer UNKNOWN、32MiB/原连续180s NOT_CERTIFIED、helper创建身份NOT_RECORDED；旧raw null/未知计数不回填。v41准备671.384854/600 STOP、v45准备584.659232/600 STOP及退役helper SHA保持。[本轮范围判决](../../logs/c010_motionspaceflow_attention_primary_JSON_20261109_v1/scope_quality_verdict.json)。

## 唯一下一单元

转向**语音事件/物理相位机制的原始方法发现与一次闭包筛查**，不再排队当前mask实现。目标是寻找能用推理时真实可得的语音事件证据改善物理帧时序、同时可与幅度抑制和人物/情绪混杂分开的新机制；普通“加音频条件”、旧差分loss、平滑、滚动或噪声路线不算新候选。

先按具体公式/通路排重，最多读取3个原始方法；对其中最有价值的新机制在同一单元读完训练/推理可见信息、事件标签来源与物理时间，给出一个保留原九项/姿态/局部与整段幅度/E/协调/全部代价的匹配及sham对照，或明确拒绝。不得假定音频能量决定动作幅度、不得借文件名补情绪或用未来GT事件作部署输入。没有新模型/数组/远端/训练预算。[冻结下一单元](../../logs/c010_motionspaceflow_attention_primary_JSON_20261109_v1/next_single_unit.json)。

[证据与发布入口](../../logs/c010_motionspaceflow_attention_primary_JSON_20261109_v1/final_state.json)。本机只做文献/源码文字分析及文档元数据核验，研究计算与传输均0；准备墙钟从本轮首artifact单独记录，之前分析耗时NOT_INSTRUMENTED，不冒充研究用时或旧预算余量。
