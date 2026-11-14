# C-010结果与讨论v56：MotionStreamer的块因果与去噪代理不直接认证FM联合修复

2026-11-09。完成[v55](2026-11-09-c010-results-discussion-draft-v55.md)冻结的[独立物理机制发现与筛查](../../logs/c010_single_pair_acceleration_identifiability_JSON_20261109_v1/next_single_unit.json)。在三个候选中排重FlowMotion，完整核验MotionStreamer原文及固定提交源码。**保留的具体正结果是：默认无时间汇总归一化时，其解码器对已完成潜变量前缀具有未来潜变量不干涉性质；但这是块级依赖约束，不是物理jerk/幅度保证。** 代码还明确显示，Two-Forward首轮使用GT加噪的单步去噪代理，不是完整自回归部署滚动。

当前不准入把该方法或Two-Forward名称直接移植为原FM的姿态/幅度/表情/协调联合修复，不创建VAE、历史替换或训练准备队列。这不是该论文无效或当前模型质量的新负结果。[证据入口](../../logs/c010_physical_mechanism_primary_screen_20261109_v1/final_state.json)。

## 三个候选及来源范围

| 候选 | 本轮处理 | 去重及选择原因 |
|---|---|---|
| FlowMotion，目标动作预测 | 读作者入口后排重，不再精读/接线 | [10月27日审查](2026-10-27-c010-external-mechanism-screen.md)已完成同类包装恒等性及目标参数化边界；无新直接反证，不重开 |
| MotionStreamer，连续因果潜变量的流式生成 | **选择完整方法筛查** | 工作台定向题名/编号/causal-latent检索未命中完成记录；沿真实物理帧组织依赖，不是上一轮生成时钟高阶导数 |
| MotionSpaceFlow，表示相关时间注意力 | 只读原始摘要，留作下一项独立核验 | 尚未采纳正文、效果或源码主张；明确排除借其名字重开噪声缩放、旧x0包装与投影路线 |

MotionStreamer来源是[arXiv:2503.15451v2，2025-04-16](https://arxiv.org/html/2503.15451v2)，读取§3、§4及附录A–E，重点核对其公式、消融和成本；不是将此预印本称为ICCV最终版逐字节归档。经[作者项目页](https://zju3dv.github.io/MotionStreamer/)定位[官方代码](https://github.com/zju3dv/MotionStreamer)，本轮固定提交`8aace3f6f5f564ae1518aa77d925ae1380070c80`（2026-09-15），只读九个相关源码/脚本文件，不安装、导入、下载数据/权重或执行其入口。不把该较晚代码提交自动当作2025年实验的精确运行版本。

原方法是文本条件、272维身体/根运动、60FPS；采用4倍时间压缩与16维连续潜变量、AR条件网络和50步DDPM头，并含Two-Forward及混合历史训练。它不是当前BEAT 15FPS、141姿态+51表情的直接FM入口。[原文§3和附录A](https://arxiv.org/html/2503.15451v2)。

## 源码证书与实际新发现

相关固定源码均已与Git blob SHA核对，另存本地SHA-256。最初通过文本patch保存时，每份副本末尾多了一个LF，九项初次字节不匹配记录保留；仅在**新的**`.gitbytes.txt`副本中移除这个额外LF，九项原Git blob SHA全部匹配。未覆盖初次副本或任何用户文件。这是文本传输核验，不是外部模型运行。

| 文件 | 本轮核对点 |
|---|---|
| [causal_cnn.py](https://github.com/zju3dv/MotionStreamer/blob/8aace3f6f5f564ae1518aa77d925ae1380070c80/models/causal_cnn.py) 6–21、24–108 | 左padding为`(k−1)d+(1−s)`；两层stride2编码；两层nearest上采样解码 |
| [resnet.py](https://github.com/zju3dv/MotionStreamer/blob/8aace3f6f5f564ae1518aa77d925ae1380070c80/models/resnet.py) 85–160 | 因果残差卷积左填充；默认norm=None为Identity，非默认时间汇总norm不能未经审查继承结论 |
| [tae.py](https://github.com/zju3dv/MotionStreamer/blob/8aace3f6f5f564ae1518aa77d925ae1380070c80/models/tae.py) 7–25、39–63 | 编/解码端硬接272；潜变量适配及decoder入口；不是可给192维原动作直接复用的模块 |
| [train_motionstreamer.py](https://github.com/zju3dv/MotionStreamer/blob/8aace3f6f5f564ae1518aa77d925ae1380070c80/train_motionstreamer.py) 115、154–199 | 两次AR条件前向；首轮diff_loss无梯度，pred_xstart替换部分latent；第二轮仍以原GT latent作标签，diffusion目标/条件重复4份；已知A段不替换且不计loss |
| [diffloss.py](https://github.com/zju3dv/MotionStreamer/blob/8aace3f6f5f564ae1518aa77d925ae1380070c80/models/diffloss.py) 23–50 | 训练随机噪声时刻、training_losses返回pred_xstart；部署sample从Gaussian调用完整p_sample_loop |
| [gaussian_diffusion.py](https://github.com/zju3dv/MotionStreamer/blob/8aace3f6f5f564ae1518aa77d925ae1380070c80/models/diffusion/gaussian_diffusion.py) 217–232、750–830 | 首轮从目标x_start作q_sample，再还原pred_xstart；这不是部署的纯源噪声全步采样 |
| [llama_model.py](https://github.com/zju3dv/MotionStreamer/blob/8aace3f6f5f564ae1518aa77d925ae1380070c80/models/llama_model.py) 33–60、123–159、815及attention实现 | 50步头、逐潜变量生成与CFG条件/无条件分支；完整运行缓存/延迟未认证 |
| TRAIN_causal_TAE.sh、train_causal_TAE.py | 原生200万TAE迭代配置、默认无额外norm传入；本轮未启动 |

[精确字节及提交清单](../../logs/c010_physical_mechanism_primary_screen_20261109_v1/exact_source_byte_manifest.json)；[初次字节不匹配记录](../../logs/c010_physical_mechanism_primary_screen_20261109_v1/local_source_byte_verification.json)。公开GET仅为文献/源码读取，不是研究服务器计算；原LAN未连接。

## 人工依赖分析：正结果是块前缀不干涉

令卷积输出索引j从0开始、stride为s。由源码padding P可知，它能读取的最右输入索引为

`j*s−P+(k−1)d=j*s+s−1`。

故stride1卷积只读当前及过去，stride2输出j读到输入2j+1。沿编码器两层stride2及其余stride1/残差/逐位置投影复合，编码latent j的最右原帧为**4j+3**。默认norm=None不跨时间混合；若比较随机编码输出，还须显式固定各位置重参数化噪声，不能把两个实际随机调用自动当作同一前缀。

解码器从latent经两层nearest上采样及stride1左卷积，输出帧r最右依赖latent `floor(r/4)`。所以相同latent前缀`z[0:m]`后接任意两种suffix时，已完成的输出`x[0:4m]`在这个确定性默认结构中相同。这是明确的结构正结果，允许增量显示已完成块；没有实例化网络或给出实际FP32逐位重放证书。

但完整重建`D(E(x))_r`可依赖原帧`4*floor(r/4)+3`：块首帧可读到同块后3帧。**块结束时可用，不等于从每一物理帧起点都零前视。** 这不构成实现bug或对论文整体因果设计的否定；它把因果索引与压缩块时间戳说清。原生60FPS块不能未经重采样/延迟声明就套成当前15FPS的4帧块。

“前缀不被未来latent改写”也不蕴含正确jerk或幅度。一个只读当前latent的解码映射同样满足该性质，而其输出的帧间变化可以很大；使输出很少变化又可降低jerk、同时损害幅度。这里是逻辑充分性否证，没有制造数值动作或重新评分。因此`H_prefix`在上述源码前提下成立，`H_prefix_implies_joint_quality`没有成立依据。

## Two-Forward到底把什么历史送回去

按固定代码，首轮条件来自GT latent前缀；diff_loss接收GT目标z，内部取随机扩散时刻并构造`z_t=sqrt(alpha_bar_t) z+sqrt(1−alpha_bar_t) ε`，返回一次噪声预测还原的clean代理。替换比例渐增并不改变这条来源。

第二轮将部分代理替换进历史条件，却继续用原GT latent监督。部署时则先有自己已经生成的latent历史，再从纯Gaussian跑完整50步头。两者的条件依赖图、随机变量及历史law不同；**不能仅因都叫“模型预测”就声称第二轮已经精确覆盖部署的完整自历史分布。** 原文所说的渐进缓解暴露偏差可在其实验背景下有用，但不是这两个law恒等的证明。本轮没有量化代理与真实滚动的差距，也没有认定该差距导致其失败或本项目抖动。

对本项目还须区别合法训练标签与部署可见信息：训练时用GT加噪作去噪输入本来合法；若据此把首轮代理当成部署可免费取得的真实历史，才是信息范围偷换。将这一步移植为原34帧FM的旧x0自教师/历史替换，仍会触及已有负控制，不能借新论文名称自动重开。

## 原生结果也有收益与退化

[原文Table 2](https://arxiv.org/html/2503.15451v2)中，相对FlowMDM，MotionStreamer的transition peak jerk由0.06到0.04、更接近GT的0.03；但AUJ为0.90，相比0.51更差，原表标AUJ为下降更好。**这已经足以阻止“论文证明各类平滑指标共同改善”的读法。** 这些是论文自己的任务/评价/训练比较，不能与本项目段内SO(3)jerk、10帧块/全60幅度或当前左右手臂成本合表，亦不构成单变量因果对照。

原文压缩器及Two-Forward消融帮助说明其原生架构选择，却没有给出当前192维E/G与音频条件的完整质量证书。纯身体表示缺少当前51表情和完整手指/关节映射；不将缺少的通道补零，不拿新的TMR评估器替当前质量门，也不以全身文本动作的自然度外推语音—表情—手势协调。

## law、全部成本与可证伪对照

一个学习型压缩器后再生成latent，得到的是decoder推前分布。即使latent分布完全匹配，除非另外证明重建与目标law相容，也不能把它当作原192维端点law原样保持的重参数化。原数据集、272表示、时间分辨率、文本条件、压缩/重建目标、AR历史规则、DDPM源和CFG都与当前原FM不同；同时替换它们不能识别“因果解码本身修复了FM抖动”的效果。

| 代价/控制 | 必须保留的界限 |
|---|---|
| 训练 | 新TAE训练、latent缓存/编码与统计、AR/去噪训练及冻结文本编码器前向都需计时；论文200万TAE迭代不是本次预算或建议 |
| Two-Forward | 代码是2次AR条件前向、首轮一次全目标去噪代理与第二轮4倍重复的有效目标批；不是原I/AT两分支估计器的等计算替换 |
| 推理 | 对原生N帧且N可被4整除，M=N/4个latent依次产生；每个latent有50步小头，CFG还含条件/无条件分支。不能把50步称为整段只做50次原网络调用 |
| 状态/延迟 | AR上下文、文本特征、latent缓存、decoder卷积历史和模型权重都计入。论文首帧延迟不等于本机/授权LAN的总时长、峰值内存或持续吞吐；未运行的缓存优化不记为已完成 |
| 姿态/幅度/表情/协调 | 当前原九项、姿态/旋转保真、full60与六个10帧幅度、表情/范围、世界手部及全部原逐例成本都必须保留；缺测的自然度/协调不填通过 |
| 完整源/恢复 | 没有准备数据、权重、运行环境、claim或新预算；不直接接原checkpoint或改变默认推理 |

一个有辨识力的**概念对照**应固定同一表示、时间率、训练数据、容量、原质量目标和历史替换策略，仅比较匹配的因果/非因果时间连接；若还要区分Two-Forward，需在每种连接内另有同调用/同随机提交的“首轮计算但不替换”sham，而不是拿单前向组比较省略掉计算差异。两边都应先通过同前缀不同suffix的结构负控制，再看完整生成质量。结构不通过就否证因果机制；结构通过但原全成本失败，就否证当前“仅靠因果连接足以联合修复”的强版本。低jerk而幅度/表情变差仍为失败。

**这不是已冻结或获准的实验合同**：当前缺少与原192维完整输出/九项目标相容的实现和合格输入/参数来源，样本、更新数、时间资源与退出/恢复条件均未发行。因而本轮结论为`NOT_ADMITTED_DIRECT_MOTIONSTREAMER_TRANSFER`，不制作TAE/Two-Forward准备版本、不下载新评估器或安排试训。正面结构性质保留，但当前项目动作质量及主要根因仍未知。

## 本轮减少的未知及唯一下一步

减少了四个具体未知：发现的是物理时间块级机制而非高阶生成时钟；其默认结构的前缀不干涉范围可逐层界定；源码Two-Forward的历史是GT加噪去噪代理而非精确部署滚动；论文自身存在平滑指标收益/退化并存，不能自动认证当前联合门。所有结论均不依赖代码执行成功或新动作分数。

唯一下一单元：完整核验已发现但尚未精读的[MotionSpaceFlow原始预印本2609.34190v1](https://arxiv.org/abs/2609.34190v1)，**只聚焦其“增量表示用因果注意力、全局表示用双向注意力”的信息/物理含义**。追踪表示的可逆性、root/anchor、噪声law、mask可见信息及时间轴，检查在表示/噪声/目标/容量不混改时是否留下可识别的物理纠错对照。若效果不可与源尺度、x0参数化、投影或文本交互等同时修改分开，就明确不能据此准入。先排重正文具体机制；已关闭的噪声缩放、旧直接x0包装、增益/归一化、投影或跨模态反向边不自动重开。只读原文/源码、人工分析，一次闭包，无模型/研究数组/远端/预算/实现队列。[冻结单元](../../logs/c010_physical_mechanism_primary_screen_20261109_v1/next_single_unit.json)。

I/AT各755更新、原完整九项、三比较REGRESSION_STOP及1115/1039/1268退化、六接收器比较17340成本/30核心、H_P_DEFICIT_ONLY=false与全部收益退化保留。自然度NOT_MEASURED，协调NOT_ESTABLISHED，原neural最终RNG/flags UNKNOWN，IO11/observer UNKNOWN，32MiB及旧连续180秒NOT_CERTIFIED，helper创建身份NOT_RECORDED，raw null/未知计数不回填；v41/v45 STOP、claim、SHA和旧路线保持。

本机只做公开原文/源码、文本/SHA、文档和人工依赖分析。研究模型/权重、动作/GT/数值数组、评分、VJP、更新、生成、SSH与远端研究均0，无新实验预算。首个产物之后的准备墙钟和发布另计；此前分析、各次公开GET的纯网络耗时未独立埋点，明确NOT_INSTRUMENTED，不冒称为0或研究计算时间。研究载荷传输为0。不改默认推理、用户代码，不提交推送Git或操作其它服务器。
