# C-010 v124：双时钟单元准入后STOP，clean-E乘数的识别边界

2026-11-10，收束 [v123](2026-11-10-c010-results-discussion-draft-v123.md) 指定的完整双时钟有限响应单元，不续接helper/依赖准备。证据：[最终入口](../../logs/c010_shared_clock_closed_JSON_20261110_v1/final_state.json)、[完整冻结合同](../../logs/c010_shared_clock_CPU_20261110_v1/plan.json)、[独立原生退出](../../logs/c010_shared_clock_CPU_20261110_v1/readback/watchdog.json)、[原stderr](../../logs/c010_shared_clock_CPU_20261110_v1/readback/worker.stderr.txt)。

## 实际终态与本轮减少的不确定性

**本次没有测到双时钟响应，假说仍UNKNOWN；命名数值单元已STOP关闭，不修复重跑。** 固定LAN、E9 checkpoint/条件包及私有源SHA、独占入口、原资源准入已通过；worker在Torch导入时因自身源码未列入允许读取集合而失败，模型构造、checkpoint解码、特征包解码、原生/时钟前向、AD/更新/GT标签/评分均0。遗漏worker自读白名单是本次工程错误，不描述成外部依赖缺失，也不据此声称目标因果假说为false。

另完成了有独立价值的源码/手工识别分析：**clean-E的 `X_E−b·vE` 乘法本身即可产生双时钟交互，即使没有额外的下游时钟调制。** 因而未来即便取得非零裸场交互，也不能把它单独归因于“学到的G时钟调制损害动作”。这不是当前E9实测、修法或质量改善；它缩小了该候选即使成功后能回答的问题。

## 冻结方案、实际动作与退出

冻结单元使用原E9及一个已开放、无GT标签的34帧条件窗口 `val_chain_00000_seed_1234`。X计划为seed1234新draw的原生FM t=1纯Gaussian源，所有调用固定同一X；不是保存的实际轨迹或GT桥状态。a=.25/.75只进入外层共享time_embed/encoder_aud，b=.25/.75进入E/G私有时间嵌入及clean-E乘数。原生t=1、port identity、原生同值重复、四角、两原生对角校验共计划9根调用，9次shared/E/G。全192场、E/G分量、四主差、交互及学习音频值都在冻结输出范围内。

原始模型类/函数AST、prefix helper和原whole-state serializer来自已绑定source_snapshot；去掉未使用的模块导入及训练器/Dataset依赖，不改变模型数值函数。仅新私有副本的外层clock实参拟作一处改动，须masked AST等价、原生身份/重复及两个对角的实际逐位相等才接受。本次未到达这些验证，不能把准备的AST方案称为已认证执行端口。没有修改原源码、默认推理或旧helper路径。

新独立180秒研究/退出读回预算、worker150秒、CPU4/RSS16GiB、CUDA allocated/reserved10/11GiB、输入8GiB、输出4MiB/单文件1MiB、命名家族32GiB、空闲GPU10GiB/RAM16GiB/磁盘48GiB，完整STOP/恢复/双原生身份与独立SHA退出条件均在激活前冻结。准备/传输另计180秒上限，不借旧三小时或v115/v123及其他单元余额、claim、nonce。研究只在192.168.50.158，原固定Ed25519 pin及WIN-V3J7UIJ7742/Administrator保持，无其他服务器。

准备/源上传/只读E9与特征字节SHA和资源准入4.125秒；研究/退出/全部回读3.687秒/180秒。准备SHA核验确实读取checkpoint与条件包字节，**不能写成0权重字节读取**；实际worker的torch.load/checkpoint解码和特征解码均0。研究worker仅散列平台源/真实平台元数据2432字节。NumPy模块已导入，数据数组解码0，Torch导入未完成。冻结资源上限不扩大，实际model/CUDA峰值和最终allocator没有被完整测得，不以0调用回填为0显存。

launcher267548、worker275124 native exit均1、forced=false；独立观察无活跃同入口，全部输出SHA已回读，旧claim/STOP及新partial保留。本机controller正确给出STOP_CLOSED_NO_RETRY并exit0，这不是科学执行成功。worker记录的21,848,064字节是导入前可见检查点RSS，不认证整个失败进程的完整峰值；supervisor保留原RSS上限检查。当前RNG/flags捕获发生在Torch导入后，本次尚未到达，`model_setup_reached=false`不等于RNG/flags恢复已实测；原neural未知不变。

## 为什么原worker的COMPLETE不能接受

原stderr精确定位 `torch.cuda._lazy_call` 收集stack→linecache/tokenize读取本次worker.py→只读审计拒绝。允许集合包含输入、私有源与运行库，却遗漏worker自身。随后异常处理中的 `traceback.format_exc()` 又触发同样的自读拒绝，原error赋值没有完成，finally错误写出 `completion.json: COMPLETE, error:null`，计数仍0。**保留这个原文件及SHA，不改写为STOP，也不以它覆盖native exit1、stderr和缺失result。** 权威最终判定依据完整退出与结果门，为STOP；该矛盾另存 [一致性收据](../../logs/c010_shared_clock_closed_JSON_20261110_v1/completion_inconsistency.json)。

这与v121“科学完成后摘要打印KeyError”不同：v121原科学结果/native0有效，本次科学模型调用根本未发生。不能把两种退出失败混为一类或把修正过的模板自动称为通过。按冻结不重试条款，本轮不补allowlist、不重跑Torch、不借余额接新版本。

## 已完成的独立识别分析

沿原源码，在给定X、empty known mask的冷窗中，clean-E条件为 `c(a,b)=X_E−b·E(a,b)`。即使E对下游b完全不变，令 `E(a,b)=e(a)`，其四角交互已经严格等于：

`I_c = c(a1,b1)−c(a0,b1)−c(a1,b0)+c(a0,b0) = −(b1−b0)·(e(a1)−e(a0))`。

所以当共享时钟改变E值时，已知的重建乘法足以在G输入产生交互；不需要E下游时间响应或新学到的clock×clock模块。若只在一个明确的仿射接收器参考族 `G=Lc+d` 中分析，则 `I_G=L I_c`，而 `I_E=0`。这是符号参考族的精确结论，不声称当前Transformer是仿射、该族已赋给真实权重或已恢复其参数。

一个完全手算的标量示例：X_E=0、e(a)=a、G(c)=c、a0=b0=1/4、a1=b1=3/4。G四角为−1/16、−3/16、−3/16、−9/16，交互为−1/4；E交互为0。这里的非零并不来自下游私有时钟调制，更不是动作抖动证据。没有在本机运行数值内核、模拟、模型或新研究数组来产生这个例子。

对可微的实际函数，重建节点的混合导数含 `c_ab=−E_a−bE_ab`。链式法则中的 `D_cG·c_ab` 因此包含已知乘数项；G自身时间/A/c交互和其它项可以同时存在，不能凭一个I范数唯一分摊。固定post-E条件c*的四角可以定义另一更窄的直接接收器对照，但那会去掉中介路径、改变估计对象；不能用该对照冒充原总效应或当下一个已准入实验。本轮关闭当前数值路线，不接该端口准备。

原v123的“有限函数交互”估计对象仍然定义良好，本分析不撤销它；新增的是其**非零解释不独占学得调制**的精确边界。off-clock四角仍不能套原Y/Z九项风险标签，更不能转成完整rollout、训练根因、姿态/幅度/表情/协调或全部成本的质量证据。

## 旧证据、收益与退化完整保持

本轮没有新动作质量收益或退化数值。保留v118局部/世界幅度反例11，v119空间D/C反向8/60和47/420，v120时间jerk反向5/60和66/540、局部jerk↓/世界jerk↑主例0，v121的32取舍例及17欠幅/13过幅/2跨过幅，v122主15的14个W增加和1个W下降、15个B增加。均不识别时钟为根因。

原I/AT全九项各755更新，讨论v5的六比较17340成本/30核心全部REGRESSION_STOP，1115/1039/1268退化、H_P_DEFICIT_ONLY=false保持；原192通道和FM1000、Gvel1000、Gtail250、Gacc500、Gjerk100、Evel1000、Eacc500、Ejerk100、semanticHuber-x0 100不改。所有旧收益/退化、自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags、IO11/observer、旧helper/native资源缺口和unknown键/计数逐字保留。新增当前失败/RSS/RNG未认证作用域单列，不删除历史未知。

继承1944条绑定，旧v119超时、v121打印exit1及其原脚本、新源/STOP/claim/全部权重数据SHA保持。未修改默认推理、未提交推送Git。完整本机工程wall未全计量；本次准备、传输、研究及退出计时独立保留。

## 独立下一步

**ONE_MOMENTUM_FM_PRIMARY_CLOCK_AND_COST_SCREEN**：转向原始方法核验，查清“momentum/velocity”的时间变量、训练目标/采样随机性、条件先验、native clean-E反解和完整质量/计算代价。已核验的入口是作者 [arXiv:2506.08796v1](https://arxiv.org/abs/2506.08796v1) 与摘要所链作者代码仓库；本轮只核验身份/摘要，不声称已读方法、实验全表或官方实现。该摘要描述的是生成步骤的速度随机分量，不能由名称直接推出物理动作帧速度/jerk改善。

下一单元一次完成v1方法/算法与作者固定代码的精确核验，区分生成时间与动作帧时间、原生收益及退化、额外训练/随机数/求解/存储成本；若无法合法映射native192/条件/反解及完整成本，明确不准入或关闭。不会重开旧随机舍入/桥/OT/平滑或当前双时钟helper路线，不做实现、训练或算力追加，也不默认把图像收益运输成手势质量。本轮没有签发下一数值预算或准备队列。
