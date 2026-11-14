# C-010 结果与讨论 v109：Match-TTSG固定源码未提供批内OT重配机制

2026-11-09。完成 ONE_MATCH_TTSG_FIXED_COUPLING_CODE_IDENTITY_SCREEN，接续[v108](2026-11-09-c010-results-discussion-draft-v108.md)。[证据入口](../../logs/c010_match_ttsg_fixed_coupling_JSON_20261109_v1/final_state.json)、[固定源清单](../../logs/c010_match_ttsg_fixed_coupling_JSON_20261109_v1/official_source_manifest.json)、[原生源身份](../../logs/c010_match_ttsg_fixed_coupling_JSON_20261109_v1/native_source_certificate.json)、[桥与读出对照](../../logs/c010_match_ttsg_fixed_coupling_JSON_20261109_v1/bridge_and_endpoint_comparison.json)。仅原始源码/HTML与手工关系，不执行作者或本仓库科学代码。

## 本轮判决与增量

**在固定官方训练路径中，OT-CFM是逐目标Gaussian条件路径，并无显式批内噪声运输分配；因此没有发现可直接替代当前配对的新OT纠错机制。** 这不是否定论文原生效果，也不是通过原方法名替已关闭跨语音噪声重配翻案。

新核验相对[10月21日方法/实验阅读](2026-10-21-c010-primary-method-and-coordination-gap.md)的增量是四份实现/配置的固定Git对象及具体训练路径。旧[10月24日条件源反例](2026-10-24-c010-conditional-pairing-design-check.md)不重做；本轮没有发现反驳它的直接证据。原“线性逐对路径不等于物理帧平滑”的边界也不重新证明。

## 1. 固定身份与读取范围

官方作者项目页指向`shivammehta25/Match-TTSG`；仓库README也明确为该论文官方实现。本轮固定commit **1dd5eeea60d4d932abee61530d72ea3efb1c0aea**，创建于2024-07-23，读取四个相关实现/配置，以及独立README身份文档。五份内容均验证Git blob SHA-1及本地SHA-256，四文件限额没有扩成额外实现追踪。[固定官方仓库](https://github.com/shivammehta25/Match-TTSG/tree/1dd5eeea60d4d932abee61530d72ea3efb1c0aea)。

| 文件 | Git blob SHA-1 |
|---|---|
| models/components/flow_matching.py | c10feffc50235ac37a8b9061b6ddf3f620a89535 |
| models/match_ttsg.py | 0ebce8cf6869595571492a7852bf19be4a8df977 |
| configs/model/cfm/default.yaml | 0d1d9609e2d05c7b0a12a26115520340ac18e584 |
| configs/model/match_ttsg.yaml | 53c1abf728a0270721605300ca73c21d06f55567 |

代码commit晚于论文2024-01-09 v2；论文实验使用的checkpoint/完整环境与本commit是否逐字节一致未认证。README仍有Matcha-TTS/LJSpeech/CLI残留，作者展示页还保留将来发布代码的旧文字；这既不能否定已取得的官方源码，也不能据此认证当前仓库可直接复现论文。未安装依赖、运行CLI或下载权重。

原文只复核必要的OT-CFM定义、联合对象及实验适用边界；[v2 HTML](https://arxiv.org/html/2310.05181v2)原字节保存，不使用PDF、不重做旧图表/用户研究分析。作者网页经本机urllib跳转至`shivammehta.me`后触发证书主机名不符，未关闭TLS校验或重试绕过；身份链另有web工具页面与官方README，失败保留。初次GitHub commit调用的字段名不匹配也保留，修正schema后固定对象成功；源码成功不算动作质量成功。

## 2. 噪声、目标与调用：没有批内重配

固定 `BASECFM.compute_loss:105–118` 对每个batch抽uniform flow time，随后直接`randn_like(x1)`生成噪声。令作者生成时钟为τ、目标联合向量为Y、标准噪声为Z、σ=sigma_min，其逐对定义为

`X_τ=[1−(1−σ)τ]Z+τY`，`U=Y−(1−σ)Z`。

对U作MSE，分母为有效mask长度和输出通道数。该函数从Z生成、X/U构造直到loss没有重排、距离矩阵、运输计划或assignment；调用它的MatchTTSG.forward把当前目标/条件传入，没有外部噪声张量供调用前重配。这个正路径核验比只搜索“Sinkhorn”缺席更强，但范围仍限所冻结路径，不声称审计了作者所有分支或训练历史。[固定flow源码](https://github.com/shivammehta25/Match-TTSG/blob/1dd5eeea60d4d932abee61530d72ea3efb1c0aea/match_ttsg/models/components/flow_matching.py)。

这里“conditional”指构造训练速度时逐目标的条件路径，不能把这个词自动解释成“保持每种语音条件源的批内最优运输”。作者背景§2.2将其归于Lipman的OT-CFM；本代码足以确定本次所问的实现身份，无需从OT名称推断不存在的额外优化器。

## 3. 对当前桥作正确的时间/终点比较

冻结本仓库`FlowMatching.training_losses:88–160`同样在当前样本形状上直接抽Gaussian：以B为干净/提供前缀的训练目标，native时钟t由clean到noise，

`X_t=(1−t)B+tZ`，`V=Z−B`，`B_hat=X_t−tF`。

忽略两模型目标空间/条件/损失差异，仅比较逐对直线核；若作者σ=0，令τ=1−t并反转速度符号，作者X/U就与这个native核相同。不是把已训练作者权重翻转时钟便能复用；时间嵌入、条件网络、mask、输出分组及全部辅助项仍不同。

作者固定yaml和缺省值均为σ=1e−4，**不等于零**。反向时钟后的作者条件路径为

`X_t=(1−t)Y+[t+σ(1−t)]Z`，`V_σ=(1−σ)Z−Y`。

沿该逐对标签代入原读出，精确有

`X_t−tV_σ=Y+σZ`。

作者τ=1路径终点本来也是Y+σZ。因此正σ不是只改时钟符号、却保持原clean端点与原x0辅助目标的零代价替换。这个等式是**逐对条件标签代数**，不是有限网络或边缘最优场每次都复现Y+σZ的声明，更不是当前E9的误差测量。把正σ复制到native，还需重新定义原Huber、SO(3)时间项和E→G端点条件的语义；当前完整九项不改，不把σ当平滑或抖动修复参数。

native的G条件`C_E=X_E−tF_E`还有detach与known区提供U回填，作者joint decoder没有同一条E→G接口。即便σ趋小，也不能据大小名称免去全192维物理/幅度/表情/成本验证。没有新sigma扫描、噪声/先验改写或训练预算。

## 4. 真正不同的对象与成本

固定MatchTTSG.forward把声学与动作沿特征轴拼接，采用text encoder输出的联合μ；训练时可让motion参与单调对齐搜索，随后将μ对齐到帧，传给CFM。函数另返回duration/prior loss，配置`align_with_motion`、`motion_prior_loss`和`prior_loss`均true，`out_size=null`。采样实现直接走Euler，先抽噪声再从0到1推进。[固定模型及配置](https://github.com/shivammehta25/Match-TTSG/blob/1dd5eeea60d4d932abee61530d72ea3efb1c0aea/match_ttsg/models/match_ttsg.py)。

本文只据相关调用确定目标/条件身份，不认证整个训练器、padding归约、默认数据配置或完整运行。μ是学习条件表示，不是免费的真实动作oracle；训练GT参与对齐与推理预测duration也不是同一个可见条件对象。作者生成声学+骨架并以文本为输入，当前任务以语音为已知条件、生成G+E，不能把声学生成通道当当前E或把125维与192维直接对应。

原文已有的原生收益保留：作者报告联合真实感/适配性及效率收益；其低步数退化、SM-50动作质量低而未纳入含动作的人评也保留。原文不生成脸/手指，不能补认证本项目自然度、表情—手势协调或全部代价。这些既有实验事实不作为本轮新测量，也不把论文50步Euler与本项目50步RK4视为相同调用/成本单位。[原文实验边界](https://arxiv.org/html/2310.05181v2#S4)。

若迁移学习联合μ/对齐/先验，应单独计新参数和监督、训练及推理图、条件表示/容量匹配、序列长度/未来可见性、mu与duration/对齐、模型/BN/RNG/EMA及全部forward/backward/RSS/显存/IO/延迟；若改采样器或σ，另计轨迹与目标分布改变。不能以作者参数更少或原生收益给当前质量门豁免。

## 本轮结论、代价与唯一下一

本轮减少了“作者OT-CFM是否提供尚未用过的批内耦合”的未知：固定路径没有；σ=0时直线核在时钟转换下已同类，正σ及联合μ/对齐/先验/采样才是有内容的差异。没有得到实际E9抖动/幅度主因、新质量收益或可执行修法，也没有撤销跨条件噪声重配的旧反例。

1152条继承绑定（1084+68，重复保留）、四实施/配置blob、一身份README blob与三份native源/config核验；无数组/权重/模型/AD/模拟/优化器/更新/LAN或研究预算，研究计算、实验准备、LAN传输各0秒。文献/源码网络获取与本地SHA/HTML/手工比较/写回非零，下载完整墙钟未全程计量；首次源码物化已成功后作者网页TLS失败导致该shell退出1，成功字节和失败边界均保留，不倒写整段全成功。

I/AT各755、v5退化1115/1039/1268、六比较17340 costs/30core、全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。九项FM1000、Gvel1000/tail250/acc500/jerk100、Evel1000/acc500/jerk100、semantic Huber100与192分母/mask/known U、默认推理不改；已有pose/幅度/表情/world-hand实测不被本轮未测覆盖。自然度未测、协调未建立、原neural最后RNG/flags、IO11/observer、旧资源/退出/身份与v79/v83/v108全部未知/STOP/claim保留，不转旧3小时余额，不搬运v2梯度或排接口重试。

**唯一下一 ONE_LEARNED_JOINT_MEAN_CONDITIONING_NATIVE_TRANSFER_SCREEN**：只针对本次固定代码中真正不同的“学习联合μ并有prior监督”条件路径，做一次完整的native可见信息/参数归属/训练监督与因果控制审查。明确若以当前可得语音/person/提供前缀预测μ，哪些只是既有信息的表示/容量变化，哪些额外监督或条件分布改变；不能暴露自由GT、把联合对齐中的GT依赖搬到推理、或把条件均值当保幅证书。复用[v62的信息等价](2026-11-09-c010-results-discussion-draft-v62.md)与[E292重建缩幅边界](2026-10-14-centered-motion-direction-and-amplitude-conflict.md)作为已知限制，不再证明同一定理/反例。

该单元须先排重学习均值/prior/残差提案；结尾给出一个能区分新增条件值、额外监督与额外容量的完整可证伪控制对象，或明确拒绝迁移。保留完整九项、全部质量/资源成本，不重开已关闭的C7/尺度补偿、重建rollout、teacher、phase/窗口曝光或跨语音OT路线；不建head、实现/训练、读数组/封存输出、运行模型/AD/远端或签新预算。一次审查闭包，不拆准备版本，active_run=false、preparation_queue=false、new_budget=false。
