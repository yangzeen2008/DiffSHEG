# 非局部传播通路核验：评价确实使用训练提交的BN运行统计

2026-11-08。接续[三个来源/六seed同向读回](2026-11-08-c010-nonlocal-policy-source-sign-result.md)，仅审查当前SHA绑定源码、原源码ZIP及已有训练闭包JSON，没有读取模型张量、启动研究进程或重算指标。

**已排除“eval不读取BN运行态，所以本次非局部效应只能经可训练参数传播”的解释。实际路径包含两个HuBERT编码器的running_mean/running_var，训练提交、端点保存、评价恢复及前向消费四环均可达。但当前摘要没有独立BN摘要，尚未认证两策略运行统计是否不同，更没有测量其质量贡献。**

## 可核对的完整路径

1. 原配置为encode_hubert=true、addHubert=true、expAddHubert=false。原SHA认证ZIP的models/transformer.py:447–453定义Conv1d→BatchNorm1d(128)→GELU→Conv1d；UniDiffuser构造encoder_exp与encoder_ges两个实例。原训练TensorPairState还要求实际tracked train-mode BN集合恰好是encoder_exp.hubert_encoder.1和encoder_ges.hubert_encoder.1，避免仅凭某个未实例化类中的BN作判断。motion_autoencoder.py中的其它BN不属于这个实际集合。
2. 原MotionTransformer.forward:524–526处理pretrain_aud_feat，结果在544–546拼接，602送入temporal_decoder_blocks。原UniDiffuser:778、822分别走表情/手势分支；818–819只有expAddHubert=true才清空手势add_cond，本配置为false。故不能把“expAddHubert关闭”误解成这两处HuBERT支路都不读取。
3. c010_antithetic_learning_backend_v1.py:401–417每个微批两分支前恢复相同入口，第二分支完成后恢复**第一分支**buffer状态，再commit_pair。246–283要求两处BN各次调用num_batches_tracked增长1，其他buffer不允许变化。实际每臂60微批/30更新已由原native认证。因此**派生**提交计数是每处+60，不是根前向120次全部累加，也不是Adam更新30次；本轮没有打开计数张量重新观测。
4. 原checkpoint:456保存encoder.state_dict；matched-exposure checkpoint_method仅改变update0030路径及估计器语义标签，没有筛除buffer。评价generation_method只改变携入E9的receipts初始化及候选track集合，严格恢复state['encoder']、t.eval_mode()均保留；原trainer.eval_mode:586–587调用encoder.eval()。因而eval不会重新用当前batch统计替代已跟踪的运行统计。
5. 上述state_dict包含持久buffer、eval使用已跟踪统计，依据[PyTorch 2.7 BatchNorm1d官方说明](https://docs.pytorch.org/docs/2.7/generated/torch.nn.BatchNorm1d.html)及[Module.state_dict官方说明](https://docs.pytorch.org/docs/2.7/generated/torch.nn.Module.html#torch.nn.Module.state_dict)。BN的可训练gamma/beta归入参数；本问题中的“非参数状态”仅指running_mean/running_var和计数，不能把全部BN等同buffer。计数在固定momentum的eval归一化中也不是直接尺度输入。

在原构造的默认momentum=.1下，60次提交后的入口统计系数是(.9)^60≈.001797，即约.180%；其余系数来自新微批统计。这是更新公式的**派生系数**，不是“99.82%实际统计改变”，更不是“99.82%幅度问题来自BN”。内容/卷积参数随训练改变，新统计的实际值与两臂差异仍未知。检视的原模型、trainer、flow及当前训练/生成适配器没有重设momentum/running统计的源码；不把该静态默认分析当新运行时遥测。

## 当前证据能排除什么

| 命题 | 判断 |
|---|---|
| 匹配评价条件和noise已排除非参数模型状态的影响 | 不成立，固定输入不固定模型内部状态 |
| 两臂端点整体SHA不同，已证明BN统计不同 | 不成立，整体参数+buffer摘要不能分离BN |
| 当前BN运行态可能影响所有来源的条件编码 | 源码通路成立；实际输出敏感性及因果份额未测 |
| BN是抖动/幅度主要原因，或应立即冻结/校准 | 未获支持；不启动该修法 |

已读当前training_closure的两个handoff，包括raw_learning_result递归键：没有独立BN/buffer数值或摘要字段。已登记model_sha256覆盖整个state_dict，无法区分参数和buffer。此结论只针对这些已选摘要，不声称全工作区不存在任何其它元数据，也不重复搜索封存日志。

源码及ZIP/原协议/配置逐SHA核对记录在[本轮目录](../../logs/c010_nonparameter_state_channel_source_JSON_20261108_v1/final_state.json)。本轮无远端连接、模型构造、checkpoint/数组payload、GPU查询、优化器、生成、风险、物理评分或Q。既有三组REGRESSION_STOP及全部收益/退化保持；自然度NOT_MEASURED、协调NOT_ESTABLISHED、所有过去neural/强停CPU UNKNOWN和whole runtime admission NOT_CERTIFIED均保持。

## 唯一下一步

一次指定LAN有界CPU读回：只核验原E9、Expose88、Expose99三个已认证端点中的上述六个buffer，检验**两候选running_mean和running_var是否逐字节相同**。相同可排除它们对固定参数下两策略差异的直接作用；不同只保留一个待分离中介，不能宣称原因。两候选参数仍不同，不能由buffer差自动分配总策略效应；相同buffer也不排除训练期间BN的间接优化路径。

完整约束见[next协议](../../logs/c010_nonparameter_state_channel_source_JSON_20261108_v1/next_buffer_identity_protocol.json)：新CPU60秒/owner90秒、准备传输另120秒，RSS更严2GiB、旧新family合计32GiB。三个输入固定原SHA；必要的不透明文件哈希仅为新读角色认证，不算新研究结果。CPU mmap读取现有checkpoint状态，禁止构造模型/优化器或操作GPU，只访问六个目标buffer数据，不读取参数/Adam存储做数值分析。明确列出反序列化元数据与可能的RNG小数组，不虚报“整个load无数组解码”。无恢复训练、校准/冻结BN、混合checkpoint推理、追加seed或新物理评价。作为一个完整工作单元实现/必要验证/一次执行，不拆成反复准备轮；失败保留STOP，不能盲重试。旧曝光/3小时余额不借用。
