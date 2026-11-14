# C-010 v123：新几何证据后的原生因果假说筛选

2026-11-10，完成 [v122](2026-11-10-c010-results-discussion-draft-v122.md) 唯一下一项。此次只进行冻结源码、既有记录与手工计算图审查；无模型、数组、权重、数值研究内核、远端、训练或新预算。证据：[最终入口](../../logs/c010_post_kinematic_native_screen_JSON_20261110_v1/final_state.json)、[候选与判决](../../logs/c010_post_kinematic_native_screen_JSON_20261110_v1/candidate_screen.json)、[双时钟计算图](../../logs/c010_post_kinematic_native_screen_JSON_20261110_v1/clock_graph_and_estimand.json)。

## 本轮结果

**排除两个已覆盖的具体候选，选出一个尚未完成的有限对照：固定动作状态与外部条件，隔离共享音频编码器FM时钟和下游E/G时钟的响应交互。** 选择依据是具体可操纵点、能够区分的命题及与旧工作的差异，不是认定其最可能有害或最可能改善动作。

本轮减少的不确定性是“新幅度/jerk证据是否足以重开旧对齐/注意力路线，以及下一次该隔离哪个原生变量”。没有新实测的时钟响应、FM根因、自然度或联合质量结论。共享音频接收FM时间这条路径早已在v16/v43/v71及共享接收者记录中出现；这里不把它重新命名为结构发现。新问题是同一固定参数/状态上、上下游时钟的四角交互，并非已测的共享供体端点交换或Mel增益实验。

## 三个候选的具体排重与可证伪范围

| 候选与源码可操纵点 | 观察和竞争解释 | 可证伪对象、质量成本与判决 |
|---|---|---|
| HuBERT 113→34的align_corners时间映射使条件相位失配；操纵点为原Dataset条件插值 | 新v121/v122显示过幅和bin内活动增加，但没有测出条件延迟。原2026-09-27底层审计已分析token中心/插值坐标，并明确不能把全部跨窗差异归因于该项 | 时间格点原命题及旧控制已完成，v20录制帧审查再次排重；本次新几何不是直接反证，**不重开插值/缓存协议路线**。未来新独立对照必须同时控制Mel、HuBERT上下文、同源时间戳及完整质量/提取/训练成本；此处不发起 |
| 线性时间注意力的低秩瓶颈必然压缩手臂时间幅度；操纵点为SA时间混合 | v122的bin内/间方差结构不能测量神经注意力秩。原信息范围判决已证明单head `QKᵀ` 的上界及残差/多head限制 | 原E/G每head64维，在34/60帧时该上界不强制丢失时间秩；残差、非线性、多层也不能忽略。**具体“必然低秩丢幅”解释不成立且已覆盖**，不启动block attention/长上下文训练。新参数量/运算/时间支撑及全部质量成本若变动须另定义，不能由本次统计准入 |
| 共享音频时钟效应与下游E/G时钟可加，无交互；操纵点为UniDiffuser外层time_embed→encoder_aud的时钟输入，保持E/G及clean-E重建使用另一时钟 | 原源确认外部Mel相同不意味着每个ODE阶段的学习音频特征相同。新几何只排除了统一少动/仅bin间位移，不支持该时钟是根因。竞争解释包括共享路径实际近零、可加主效应、下游时钟/state/clean-E作用、非线性交互但有益或无害 | **选此有限零更新对照**。在固定X/C/H/person/prefix/PE及状态下，四角完整192维场交互若非零，反驳本有限格的加性；零不证明共享效应为零、总体加性或动作改善。不在off-clock状态套GT风险标签，不训练、不改默认。实际前向/状态恢复/完整成本须在一个完整后续合同内冻结，未批准执行 |

只对这三项作本次候选判决；Mel gain、BN-only、CFG、μ、clip/Adam、旧suffix gain/helper、原I/AT与关闭锚定/投影/平滑路线不排队。原时间信息范围判决针对mask/中继/函数类，仍有效，不把本次时钟干预写成“同参数即单独改信息范围”。

## 冻结来源与实际通路

以原source_snapshot已提取的transformer文本为准，SHA `71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df`，以及v71的原配置/runner身份和factory证书。没有依赖当前Dataset/Trainer与历史实现逐字相同，也没有打开原ZIP中的封存载荷。原配置为transformer_encoder、mlp_includeX、cond_residual=true、classifier_free=false、PE=pe_sinu、8层、latent512、Mel128、共享拼接256、独立HuBERT、clean-E x0及prefix20。

在原UniDiffuser `_forward_impl` 750–759，外层time_embed读取FM timesteps，所得emb传入encoder_aud，输出与原Mel拼接；SA与FFN的StylizationBlock都可经scale/shift使用该emb。原audio encoder调用的xf=None，cond_residual=true会先走x+x_ori，这个已知事实也见v71；不把它作为新gain机制重开。实际训练后的残差投影是否近零未知，zero_module仅是初始化事实，不能外推现有权重。

原E/G的MotionTransformer另有各自时间/人物嵌入；clean-E在FM下明确使用 `expression − (timesteps/1000)·exp_noise_t`，已知prefix用原GT值替换，随后detach。detach不使重新前向的条件值与共享音频时钟独立，也不阻止G输出发生变化。原输出为gesture field与expression field拼接，共192维。

## 要识别的双时钟函数

令a仅进入**共享外层time_embed和encoder_aud**，b进入**E/G私有时间嵌入以及clean-E的b乘数**。固定同一动作状态X、raw Mel C、HuBERT H、人物、长度、已知prefix值/mask、PE、参数/buffer/flags/RNG：

```text
A_a = concat(C, U(C, e_outer(1000a)))
vE_ab = E(X_E, 1000b, A_a, H, ...)
c_ab = K·GT_E + (1−K)·(X_E − b·vE_ab)
F(a,b) = concat(G(X_G,1000b,concat(A_a,c_ab),H,...), vE_ab)
```

此式是原计算图的符号提升；不是已经实现、运行的端口。a=b恢复同一模型在该X上原调用的函数。下游b处理是整个原生包，包括私有时间嵌入和clean-E乘数，不声称单独识别其中之一。a不改变Mel、HuBERT、语音帧时刻或运动位置编码，也不是更换共享音频参数供体。

取两个预先指定a水平、两个b水平，定义 `I = F(a1,b1)−F(a1,b0)−F(a0,b1)+F(a0,b0)`。必须同时保留两个共享时钟主差与两个下游时钟主差；否则I=0可被误读为共享路径不活跃。I非零仅是所选有限格、固定X的响应非可加性，不是连续混合导数、唯一因果份额或有害性证书。完整E/G/192响应都要保留，不由G一项或范数抵消总输出。

固定X而改变b通常离开原native bridge或实际轨迹支撑。**四角裸场可以定义，但不能把原Y/Z派生的九项风险标签搬到这些off-clock输入并称“真实风险改善”。** 同样不能从这种瞬时场响应直接推出世界幅度、jerk、姿态、表情、自然度或协调。若以后要测原生完整rollout或训练纠错，那是另一明确因果和质量成本问题，本轮不自动批准。

## 后续完整单元的退出条件

唯一下一是 **ONE_SHARED_AUDIO_CLOCK_FINITE_RESPONSE_OR_CLOSE**。先查合法已开放记录是否已经保存这四个精确时钟角和同输入身份，覆盖则复用；不能用共享端点供体差或原Mel gain差代替。否则同一单元内一次性完成源/权重/旧缓存/输入状态可得性、时钟接线、原a=b身份与同值重跑、E/G/192完整响应、flags/BN/RNG/模式恢复、原全部质量成本、固定样本/时钟/调用数、独立原资源/时间/STOP/退出的完整冻结。原生训练来源是34帧，不因已有full60生成统计自动创建60帧条件。仅在现有授权内合法可执行才做一次有界零更新前向，若不能完整闭合即明确关闭并转独立分析。

不复用v115旧gain helper工程、STOP、claim或余额，不逐个修缓存/接口；不先发“ready”然后分拆另一次准备。正式数值合同尚未签发，本文的符号四角不是数值样本、步数、资源或训练授权。提议的实际时钟格、固定X来源和调用上限必须在执行合同中最终冻结；不能事后扫时钟找非零，更不能用模型/CPU通路成功宣称质量收益。

## 全部旧质量、代价和未知保持

v118—v122当前新物理/派生结果保持：局部幅度改善/世界幅度退化主例11；空间D/C反向8/60，时间jerk D/C反向5/60；jerk误差改善而幅度误差退化32，17欠幅加深、13过幅加重、2跨过幅；15非欠幅主例B全增加、W有14增加/1下降。它们约束简单解释，但不能反向选择时钟为根因。v122报告末句“本轮无新运行”位于下一步段，应理解为未启动下一任务；其正文明确记录已完成CPU分析。本稿明确当前无活跃运行，不将旧实际研究计为0。

原I/AT各755全九项、讨论v5六比较17340成本/30核心全部REGRESSION_STOP、退化1115/1039/1268、H_P_DEFICIT_ONLY=false保持；原192和FM1000/Gvel1000/Gtail250/Gacc500/Gjerk100/Evel1000/Eacc500/Ejerk100/semanticHuber-x0 100不变。所有收益与退化、姿态/幅度/表情成本、自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags及IO11/observer、旧helper/native资源缺口/unknown计数不改。

本次0模型/前向/AD/更新/数组/权重/物理或质量评分/研究远端/传输/预算，实际工作为源码文本/AST/SHA、既有文档排重及手工函数识别。全部本机工程wall未全计量，不报0秒。继承1925条绑定，原v119超时、v121科学收束后controller打印exit1和v122新副本修正均保留；不改默认推理、不覆盖用户代码、不提交推送Git、不操作其他服务器。当前无活跃运行、无准备队列、未签新数值或训练预算。
