# C-010 结果与讨论 v72：冻结一次当前输入上的Mel增益前向中介诊断，六次前向、零更新

2026-11-09，完成[v71](2026-11-09-c010-results-discussion-draft-v71.md)唯一后续的完整合同设计。**准入一个完整、条件式、一次性的零更新设计；尚未实现、发grant或运行。** 它测量原E9在一个固定当前输入/桥点下的Mel-only尺度响应，以及直接音频与E条件值路径的受控前向差。不是训练，不改detach，也不把桥点loss当动作质量。

完整合同由[protocol_proposal.json](../../logs/c010_mel_gain_forward_mediation_design_JSON_20261109_v1/protocol_proposal.json)与[必读执行补充](../../logs/c010_mel_gain_forward_mediation_design_JSON_20261109_v1/execution_contract_clarifications.json)共同构成；二者缺一不准入。下一工作单元应一次完成实现、受影响检查、全部实际门后的一次执行与收束，不再拆接口准备队列或询问开始口令。本轮仅来源/元数据/设计，无权重、特征/动作数组、模型或远端读取。

## 问题、排重和估计对象

v71已排除“冻结结构保证Mel增益不变”，实际E9响应仍未知。本设计不重跑E102音频可预测性、I/AT、旧receiver模型混合或未完成的参数VJP；这些处理量与本次Mel输入缩放不同。v45/v63未执行候选保持封存，不导入、修补或复用其runner。

读当前train key00000的一条记录，和当前train HuBERT00000.npy，先记录其新内容摘要并固定RAM副本。因此估计对象是**当前这条已绑定输入上的E9 eval函数**，不补成“与历史E9训练时逐字节相同”。旧manifest UUID与历史payload未知按v64保持。clip/帧声明来自已有builder/log/grid合同，不冒充新原始WAV/BVH重建。

## 样本、状态和源的冻结

| 项目 | 唯一取值/规则 |
|---|---|
| 记录 | train index0、key00000；34帧、G141/E51，B=1；无val/test或换样本 |
| 身份 | 既有首片声明1_wayne_0_100_100；冻结建库式int(prefix)−1给expected id=0，原one_hot/style维30 |
| 桥 | 一个FP32 Gaussian Z，CPU generator seed2026110901；原固定桥，τ=0.5、网络时间500 |
| 前缀 | 仅known20；原maker显式unconditional_probability=0、context_noise_std=0.02，seed2026110902；提供的GT/mask及上下文噪声一次生成后固定 |
| 干预 | 仅Mel×1或×2；HuBERT、人物、sem、Y/Z、prefix、桥及全部其它输入相同；不重提音频特征 |
| 模型 | 原E9，ep9/total_it3010、完整参数SHA及156042224参数坐标核验；不构造/恢复Adam，不更新 |
| 测量模式 | FP32 eager、eval、no_grad；autocast/TF32关闭、确定性算法；不称历史训练/推理模式重现 |
| 源 | 绑定原ZIP成员及实际新消费者；不强求当前Dataset/Trainer回退到归档SHA |

读取范围须诚实：pickle一次会物化完整九字段，包括未用于计算的wave/word/emo。LMDB共两次get：一次解码，退出前再读同key原字节作SHA guard，不再解码。HuBERT一份特征加载并前后原字节核验，按归档linear/align_corners=True插值；统计文件使用冻结训练AA/face身份与原std规则，不加新floor、不删通道。任何shape/id/manifest/stat/内容控制不符即STOP，不调数据。

E9父文件、model语义SHA、配置、ZIP、六个统计/manifest绑定及host pin均已在合同中列出；大载荷本轮没有重新读取。实际运行须在授权主机重验，不能拿本机声明代替。

## 六次前向和条件夹持

记Y_ij为G读取增益g_i的共享音频A_i和增益g_j所产生的E条件c_j；g1=1，g2=2。

| 顺序 | 增益与G条件 | 用途 |
|---|---|---|
| N11 | 1，原生c1，捕获c1 | 基准 |
| N22 | 2，原生c2，捕获c2 | 原生总响应 |
| C21 | 2，夹持c1 | 固定基准E条件的音频路径 |
| C12 | 1，夹持c2 | 固定基准音频的E条件路径 |
| I11 | 1，同值夹持c1 | 必须逐位重现N11 |
| I22 | 2，同值夹持c2 | 必须逐位重现N22 |

每次都完整重跑原joint root，不免费借用共享编码/E结果。私有G pre-hook只替换1×34×307入口的最后51维，前256维必须逐位保持；两份c在已知区应均等于同一提供GT。E输出、共享A和各私有HuBERT编码须在相同增益/固定输入时重现；不把E/G两套不同权重的HuBERT编码误要求互相相等。

总差Y22−Y11、两种顺序的受控差与交互Y22−Y21−Y12+Y11全报告，不输出“中介百分比”。夹持是程序内反事实，可能离开真实输入联合分布；Mel-only也不是波形增益联动全部音频条件的物理效果。

固定桥只复用已绑定纯FixedBridgeInputs/installed_fixed_training_loss的两个抽样替换点，其余原FlowMatching与Trainer forward/backward_G保持。源码AST核验training_losses只有一次model调用且无直接autograd调用；实际hook计数仍必须独立核对。[源级调用证书](../../logs/c010_mel_gain_forward_mediation_design_JSON_20261109_v1/flow_training_losses_source_certificate.json)。旧训练adapter会创建Adam、固定另一批索引，旧E265 runner含另一GPU身份；本设计明确禁止整套实例化它们。

## 原九项、科学判据与全部成本

六次均由原backward_G构造全部九项及total，不做loss选择：1000 FM主项；1000角vel、250tail、500角acc、100角jerk；1000/500/100表情三差分；100 x0 smoothL1。原192通道分母、真实sem、known-prefix anchoring、AA/face统计和mask归约不变；缺项、增项、非有限或总和校验失败即STOP。

| 计数 | 合同上限/预定值 |
|---|---:|
| 独立当前记录/时间/前缀模式 | 1/1/1 |
| joint root / shared audio / E / G | 各6 |
| 原九项构造 / 加权标量 / totals | 6/54/6 |
| 原角运动学 / joint expression temporal调用 | 12/6 |
| AD / optimizer / update | 0/0/0 |
| full60动作 / 独立质量producer / Q consumer | 0/0/0 |
| checkpoint / 原始向量输出 | 0/0 |

同值控制要求完整输出、端点、原九项及total等逐位一致。确定性算子不支持或观察到不同，不放宽阈值、不重跑。科学非零分辨门为差的L2 norm大于10×[最大同值误差+eps32×(两操作数norm之和+1)]，并保留全部原始标量。两者均未解析仅记UNKNOWN_RESOLUTION；一个有效非零反驳的只是这个有限case的对应零响应，不是总体根因或有害敏感度。

原九项是固定桥训练端点/场的诊断量，**不是六个生成动作，也不算姿态、幅度、表情、协调或自然度质量通过**。全部动作质量、实际推理代价与联合改善仍NOT_MEASURED。正结果不自动追加窗口、seed、增益、时间或训练。

## 独立时间资源与一次退出合同

本设计提出一个新360秒连续研究上限，尚未激活，阶段为setup120、measure120、restore90、exit30。准备加传输另有保守总wall480秒，420秒后禁止新启动；传输有60秒子上限并单独计时，不额外增加60秒额度。旧3小时、v41/v45/v63余额不消费。下一工作单元若跨轮，沿用同一身份与时钟，禁止重置。

仅固定192.168.50.158 / WIN-V3J7UIJ7742 / Administrator和原ED25519 pin。实际CUDA:0身份重新读取，不复制已知失效的旧GPU UUID/名称。原更严格门继续适用：owned tree RSS≤6GiB、CUDA allocated≤6GiB/reserved≤7GiB、CPU线程1、loader0；启动free GPU10GiB/RAM16GiB/disk48GiB，运行free disk16GiB。科学JSON/审计8MiB、单JSON1MiB、新软件4MiB、scratch64MiB、新family增量128MiB、共享总账32GiB及原输入footprint40GiB。没有模型/硬件实测可在本页填通过。

每个local helper、LAN owner/worker/watchdog保存PID＋创建身份＋源SHA与原生退出；owned Windows Job及统一QPC deadline约束全树，未知或STOP不重启。host入口RNG/flags、E9加载后model baseline、eval测量case baseline分开记录；六次前各自恢复case状态，最终恢复host/model状态、共享opt别名、移除hook/private绑定并核验参数/buffer/allocator与来源SHA。不得用fresh worker回执补旧neural RNG/flags、IO11或observer未知。外部工作影响资源时只停止自己的任务。

## 本轮额外消除的两个工程歧义

第一，v63未执行候选按filenameprefix原值检查ID，与归档建库−1公式不同。本设计给Wayne首片expected id0、one_hot维30；不改旧候选、不声称该错误曾在运行中发生。

第二，旧v44 quota列表含30个非绝对路径字符碎片，不能作为相对路径拼入FS，也不能默默继承后声称完整总账。新账本以旧shared-audio方案102个合法绝对根为来源，合并旧列表其余合法绝对根得到106个声明根，再加入实际current c010目录和新prep/run/work根，按原解析文件路径去重计费；字符碎片留在审计中，不改旧文件。所有旧根仍须在授权主机做元数据总账，缺范围或外部reparse/UNC即STOP，不删旧数据腾配额。[总账来源审计](../../logs/c010_mel_gain_forward_mediation_design_JSON_20261109_v1/quota_source_audit.json)。

这两项是来源/设计修正，不是科学结果，也不证明实际运行资源、IO或恢复已通过。[条件准入判决](../../logs/c010_mel_gain_forward_mediation_design_JSON_20261109_v1/admission_verdict.json)。

## 旧状态与唯一下一

所有旧数据/权重/SHA/STOP/claim/raw null/unknown保留，默认推理和用户代码不改，无Git提交推送或其它服务器操作。I/AT各755更新、v5回退1115/1039/1268、六比较17340成本/30核心、H_P_DEFICIT_ONLY=false及自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags与IO11/observer UNKNOWN、旧32MiB/180秒NOT_CERTIFIED和helper身份NOT_RECORDED保持。

唯一下一为**ONE_MEL_GAIN_FORWARD_MEDIATION_COMPLETE_IMPLEMENTATION_AND_ONCE**：按本完整合同一次实现、受影响检查、实际身份/资源/输入/源/状态/IO/退出门后自主激活一次有界执行，完成六次前向、全成本及恢复/退出/SHA闭包；未齐门或超准备上限则STOP，不拆版本、扩算力、改变样本或重开旧任务。不要求用户再发开始口令；这不是训练授权。[下一单元](../../logs/c010_mel_gain_forward_mediation_design_JSON_20261109_v1/next_single_unit.json)。

本轮减少了干预定义、调用/原九项成本、当前样本身份与安全恢复合同的不确定性；实际E9响应和动作质量仍未知。[证据与发布入口](../../logs/c010_mel_gain_forward_mediation_design_JSON_20261109_v1/final_state.json)。
