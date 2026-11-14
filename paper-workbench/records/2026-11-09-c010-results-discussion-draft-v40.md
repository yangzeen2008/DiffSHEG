# C-010 结果与讨论 v40：准入固定25步的条件匹配2×2设计，执行合同尚未激活

2026-11-09。完成[v39](2026-11-09-c010-results-discussion-draft-v39.md)冻结的[完整因果设计与准入审查](../../logs/c010_staged_endpoint_generator_screen_JSON_20261109_v1/next_private_G_condition_matching_factorial_design_review.json)。无活动研究运行需要续接。**准入一个固定样本、固定25更新/臂、完整2×2和未更新基线的有界科学协议；下一工作单元必须一次完成实现、受影响验证和满足全部门后的自主执行，不能再拆接口准备。当前没有训练、实验owner/claim或已激活预算。** 7200秒研究/600秒独立准备传输是本次新上限提案，不是旧3小时或任何余额。

本轮降低的是训练量、条件目标、生成顺序和优化器规则混淆，以及完整评价/调用/资源闭包的不确定性，没有新增动作质量证据。v39的理想条件机制正例和当前权重直接重排反例保持，不把训练许可写成改善已经发生。

## 排重与新直接依据

已核对[E-024早期隔离](2026-09-25-v5-low-lr-gesture-isolation.md)、[E-138完整隔离与负结果](2026-09-26-v5-late-gesture-isolation-admission.md)、[已知区E置零适配](2026-10-24-c010-known-expression-source-isolation.md)、[I/AT v5](2026-11-08-c010-results-discussion-draft-v5.md)和[曝光设计](2026-11-08-c010-matched-exposure-causal-design-review.md)。E-138已做E9/Adam1510、755次G更新、全38468窗；保留逐值E但段内jerk只改善3.36%，手指/部分来源退化，不能重跑或把“只训G”当新修法。该旧方法还在train前向使用非G批内统计、更新后恢复buffer，不等于本次冻结非G前向为eval。

新问题不是再试隔离、AT、曝光或已知区屏蔽。v39在同一固定混合的τ=1/2直接给出动态m条件与clean-E条件的G场差16/105，并从实际源码确认当前G训练条件是m_τ。此次改变的是**训练中表情条件所代表的随机变量**，并用生成条件交叉检验匹配效应；不新增teacher/critic/reflow/ES、额外loss或幅度增益。旧控制的原理可复用，旧755步、旧I/AT与旧质量研究不重做。

## 因果对象与唯一科学预测

固定两个训练终点M、T：M只用冻结E产生的动态clean估计m_τ作G条件，T在同一位置使用配对观测clean-E。两者只更新G私有参数、数据/步数/随机流/优化器完全匹配。每终点都做动态D与固定最终E*的分阶段S生成，得到P00=M/D、P01=M/S、P10=T/D、P11=T/S；R为未更新E9动态基线。

对任一原五核心raw指标L（越小越好），预冻结交互为

    I_L=(L(P11)−L(P10))−(L(P01)−L(P00))。

主预测H_match：五来源×两seed的等权panel均值上，原左/右段内jerk、左/右full60幅度绝对误差和双臂姿态RMS的五个I_L均严格小于0。任一为0或正，反驳这个有限预测；控制或身份失败为UNKNOWN。逐例、来源均值、训练主效应、生成主效应和交互全部保留，不挑来源/seed，不跨单位加总，不作显著性或人群效应宣称。

H_match成立不等于合格修法。P11/R必须仍经过原五核心5%收益与全部逐坐标STOP的原Q判定；其余九个比较同样完整报告。计算/存储/延迟有任何增加均原样报告，不能把“质量门通过且资源未超限”写成全部代价Pareto支配，自然度/协调也不由此自动建立。

## 已有合法来源链与冻结样本

原E9文件1878148394字节，声明SHA为7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9；父模型摘要47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5，完整Adam1510状态摘要沿原protocol。来源为已完成曝光任务的[只读执行定义](../../logs/c010_matched_exposure_execution_CPU_20261108_v1/definition.json)和其绑定的原protocol/config/源码快照；仅继承payload身份与数学，不继承任何旧owner、grant或步数权限。本轮没读取checkpoint/源码ZIP/数据数组。

训练只许原train根，38468窗。用绑定原Torch环境的CPU Generator(seed=2026110910)执行randperm(38468)，取前6400个不同索引，顺序不变。该算法和cache身份现在冻结；实际索引canonical SHA在LAN setup、任何更新之前生成并提交，不按结果换样本。本机不运行此研究排列。两臂每臂50微批×128=6400呈现、累积2得25更新；同一6400索引全部使用，不插入Wayne88/99曝光窗或任何val标签。训练读取树和原motion/HuBERT manifest、四份统计SHA逐项继承原protocol；执行时须认证实际只读源文件/索引身份，未认证则STOP。

随机日程两臂均为原独立双噪声I估计器，绝非I/AT差异：Z1/Z2/flow-time/其它流seed依次2026110911/12/13/14；原0.2无前缀混合、0.02 context noise、标签/字段/归约保持。每臂100实际root前向/100参数VJP、25累积后clip/Adam；两臂共200/200、50更新，仅两个固定终点，无中间评价或择优。

评价固定原00000/01000/02000/03000/04000五来源、seed1234/4321、cold-self-history、四窗34帧得到60提交帧、RK4-50、原后处理设置。它们是反复审阅的development panel，不称独立holdout；真正封存确认保持关闭。重叠窗、同一训练日程、两推理seed不算独立训练重复。训练/评价录制身份采用已完成来源审查，不再次扫描原录制或重做身份实验。

原LAN material_index路径本机不存在，但[本机只读副本](../../logs/c010_matched_exposure_materials_CPU_20261108_v2/material_index.json)逐字节SHA=e87aeeb98bb6edc77c164a85c0f04f4cefb0c2e9299c758e33d130c95ad971bb，与原执行定义完全一致，含10份E9捕获/metric/噪声与条件见证。只继承该E9基线，不继承曝光bank、I/AT终点或risk数组。实际payload仍只在LAN按原绑定核验；携入不齐则STOP，不自动重新生成旧R来补缺。

## 隔离、原九项与Adam：不能暗改裁剪

固定所有非encoder_ges.*参数、buffers及Adam矩/步号；E、共享音频和外层共享时间模块在两臂训练前向均为eval，G为train。**冻结更新不等于关闭非G参数的requires_grad**：仍保留原全部九项、全图反传、原累积/成对平均和全模型norm0.5裁剪，然后才将非G梯度置None，执行G的Adam更新。否则会暗改clip缩放规则。完整恢复父Adam1510，唯一参数组元数据改动为两臂相同LR2e−5；G步号1510→1535，其余矩/步号保持1510，声明LR改动不伪称原参数组全字节相同。

表情项对G私有参数的直接梯度可为0，但原项仍求值并参与完整梯度/裁剪语义，不能删除。协调及共享音频梯度也按原图保留再丢弃其非G更新。效应包含G私有BN、Adam与clip中介，不称纯条件数值的线性作用。两个臂都是这个共同隔离背景，不声称M是旧全网训练的逐步复现。

T只在原G表情拼接口替换未知未来E条件为本批实际clean端点；已知prefix仍使用同一供应prefix（含声明context noise），不得用未来GT覆盖history。E自身输入/输出/标签、音频/Hubert、人物、G状态和目标Z−Y、detach及所有原loss系数不变。全root保留E计算以满足原九项；不得把来自配对clean-E的合法条件偷换成未来G标签。原源码、默认推理和旧执行器不改，只允许新实验适配。

## 分阶段生成必须按组件计费

简单每阶段调用完整root会把aud/E/G各翻倍，拒绝将其作为本协议正式实现。S必须在每个窗口先完成E，再完成G，随后共同推进history：E阶段调用冻结共享前端和E分支，并缓存该窗口同stage-key的128维音频h；G阶段在相同时间节点从缓存重建原音频口，使用固定最终E*，只调用G。该前端只读C/时间/mask且处于eval，源码提供复用依据；**实际逐字节相容性尚未验证**，不是已知缓存成功。

缓存上限：200节点×34帧×128×FP32=3481600字节，加共同C17408及最终E6936字节，声明数值载荷3505944字节/窗口；实际所有持有trace合计仍≤8MiB/例。仅保留当前窗口，G完成即释放，不积累四窗银行、不写中间动作/特征数组。root外层时间embedding只在E/front阶段求值，不重复作G共享前端；G自身人物/时间/Hubert模块仍计入G分支，不能漏计。

| 新执行工作量 | 调用量 |
|---|---:|
| 两动态格，10例×4窗×200root | 16000 root，内含aud/E/G各16000 |
| 两分阶段格的E/front阶段 | 16000 composite，aud/E各16000 |
| 两分阶段格的G阶段 | 16000 G分支；front/E新增0 |
| 固定端口等价控制 | 16额外完整root，aud/E/G各16 |
| 两臂训练 | 200完整root/200VJP，aud/E/G各200 |
| **完整新增组件总计** | **aud/E/G各32216；参数VJP200、更新50** |

不能把48000生成调度调用说成32000 root，也不能把嵌套aud/E/G求和当成三倍独立root。16控制固定为每终点在00000/1234首cold窗的首个E外步四stage、首个G外步四stage：新分支/缓存值与同状态同条件的完整root参考逐字节比较，输出丢弃不评分。它是新端口的受影响验证，不是重跑已拒绝的零更新重排改善实验；不再做额外neural smoke、旧整套回归或剂量探路。

两臂顺序独立冷恢复，只允许一个模型/优化器resident，丢弃模型引用必须有weakref/实际内存见证。缓存和重新调度的API/同步/显存/首G延迟另计，不能因组件调用相同就宣称总延迟相同。所有格按原完整192维初始/前缀noise绘制后拆分，逐窗SHA与合法R见证对应，不能只靠相同seed；新随机流/flags回执不修复旧neural UNKNOWN。

## 50捕获barrier、40新指标与十个全成本比较

四格×10例=40份新完整预测，加10份合法R携入，全部50份的来源/条件/noise/提交SHA、所有格full60 E对R逐字节控制通过，才允许评价角色打开GT。训练角色只读train，生成角色读取未来评价GT为0；T训练的clean-E是显式train标签读取，不能写成整个任务label reads0。原统计/GT与10份R指标只作携入和角色级核验。

40个新原物理producer、10旧metric携入。完整十对为四格间六对及每格/R四对，每对原2890成本/五核心，合计**28900成本/50核心**，不替换旧17340/30证据。十个JSON角色各≤60秒并原分片、单文件1MiB、输入/输出各32MiB，保留所有收益/相等/退化与来源行。交互只从预定五核心原raw量作同单位差中差，不给28900异质成本造总分。新固定神经risk-grid调用0，训练九项逐微批记录，不能以省略额外risk重放称删原质量门。

若候选没有通过原全部门或H_match不支持，记录有限负结果并关闭这一固定剂量，不加步、不加seed、不改loss/幅度门或挑单格作赢家。25步阴性不等于所有条件学习不可能。即使质量门过，也须完整报告自然度/协调未知、部署资源变化与生命周期证书，不自动改默认模型或启动长训。

## 新硬上限、STOP与唯一后续

研究总7200秒，各阶段由同一总截止夹取：SETUP与身份/SHA/日程300；TRAIN_M600；TRAIN_T600；GENERATE与16控制3600；SCORE40共1200；十JSON共600；FINAL_SHA/恢复/退出300。单次原指标角色≤60秒且受剩余评分阶段夹取，不为40角色重授总额。准备/传输600秒单列；新上限是设计资源配置，不是ETA、已用时间或已发行owner权限。

保持原LAN 192.168.50.158 / WIN-V3J7UIJ7742 / Administrator及固定ED25519 SHA256:U3foVZA/I/RNhdkDI5Ki65naleftykBetPMzZb6YjgQ，使用原固定身份校验连接；不接触其它服务器。本机只协调、源码/元数据检查和传输，不做Torch/数值研究。保持RSS16GiB、CUDA allocated10/reserved11GiB、trace8MiB/例、checkpoint3GiB、原所有family与新root/partial去重总32GiB、软件16/input40GiB、启动freeGPU10/RAM16/磁盘48GiB、运行磁盘16GiB，继承更严角色CPU/IO门。两新终点均在这个合计配额内，不能每臂重授32GiB，也不能删除旧数据腾挪。

任一SHA/来源/训练隔离/端口/噪声/E控制/finite/资源/截止失败即保留STOP/claim及实际native/可能partial，不同失败轮盲重启。主机/资源门或全部源码身份未过，不发新运行grant；原权重与旧源码不覆盖。不得用finally或新进程退出把未知更新数/32MiB或旧RNG补为成功。清理和当前RNG/flags/所有创建身份退出须实际回读；残留或缺见证则runtime NOT_CERTIFIED，完整已完成数值与生命周期判决分列。任何CPU尾部消费也须受原剩余总截止和已完成barrier约束，不重启神经阶段。

唯一下一工作单元：**将本固定协议一次实现为独立执行闭包，只验证新条件口、eval隔离/全图clip、分支缓存/计数、50捕获与十比较、配额/生命周期的受影响部分；全部门成立后依长期授权自主签发本次新有界grant并执行至完整评价和退出，否则具体拒绝。** 不要求“开始/继续”，不发fixture/接口版本队列，不改科学样本/步数、预算或原门。现有只读定义是蓝图，旧入口硬编码I/AT、全552更新/30捕获等，不能直接替换路径激活。

本轮机器[final_state](../../logs/c010_private_G_condition_factorial_design_JSON_20261109_v1/final_state.json)与[protocol_proposal](../../logs/c010_private_G_condition_factorial_design_JSON_20261109_v1/protocol_proposal.json)完整冻结上述对象。当前远端连接/worker、动作/权重/GT数组、拟合/梯度/更新/生成/新质量/Q均0；本机仅公开文档/JSON/源码读取与元数据发布。实际文档准备墙钟NOT_INSTRUMENTED，LAN传输0，旧余额未用。v5 I/AT完整负结果、所有后续收益退化、H_P_DEFICIT_ONLY=false，自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN、旧IO11/observer UNKNOWN、32MiB、旧连续180秒NOT_CERTIFIED保持。未识别实际FM主因或合格联合方案，无Git提交推送或其它服务器操作。
