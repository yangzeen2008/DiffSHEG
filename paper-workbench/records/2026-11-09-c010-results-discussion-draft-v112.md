# C-010讨论v112：官方联合μ是文本上下文与时长展开，不是native逐帧音频均值

2026-11-09，完成[v111](2026-11-09-c010-results-discussion-draft-v111.md)的 ONE_MATCH_MU_ENCODER_TEMPORAL_CONTEXT_CAUSAL_SCREEN。新增三份官方固定blob，连同既有固定模型源码核验。**关闭当前以Match-TTSG联合μ为依据的native迁移线：原方法的上下文/对齐机制与v110对象不同，没有新的直接native证据证明它解释段内抖动或幅度失配。** v110控制对象与未测问题保留，不是永久禁止学习条件表示；只有新直接证据才能重新论证这条已关闭路线。[证据入口](../../logs/c010_match_mu_encoder_context_JSON_20261109_v1/final_state.json)。

## 固定来源与准确运行路径

沿用v109官方commit `1dd5eeea60d4d932abee61530d72ea3efb1c0aea`，本轮只新增：

| 官方文件 | Git blob SHA-1 |
|---|---|
| [TextEncoder及其直接层](https://github.com/shivammehta25/Match-TTSG/blob/1dd5eeea60d4d932abee61530d72ea3efb1c0aea/match_ttsg/models/components/text_encoder.py) | c93d114a32e3b5f1c5057f8c112dbf59ec2df72c |
| [encoder默认配置](https://github.com/shivammehta25/Match-TTSG/blob/1dd5eeea60d4d932abee61530d72ea3efb1c0aea/configs/model/encoder/default.yaml) | fc4f1a1fc591b0e98b64ad574205d2f5205dc6bb |
| [mask、时长展开与duration loss](https://github.com/shivammehta25/Match-TTSG/blob/1dd5eeea60d4d932abee61530d72ea3efb1c0aea/match_ttsg/utils/model.py) | 869cc6092f5952930534c47544fae88308e96abf |

三份连接器原内容、Git blob SHA-1和本机SHA-256逐份绑定。没有安装依赖、import模型或执行源码。调用者复用[v109固定模型](https://github.com/shivammehta25/Match-TTSG/blob/1dd5eeea60d4d932abee61530d72ea3efb1c0aea/match_ttsg/models/match_ttsg.py)，不重新下载论文或旧四份实现。

`TextEncoder:378–410`输入是离散文本token、长度和可选人物embedding。token embedding经过prenet、上下文Encoder、1×1 `proj_m`得到**token轴**的联合μ_x。默认prenet为3层kernel5 Conv+channel LayerNorm+ReLU/dropout0.5及残差；Encoder为6层、2头、kernel3 FFN、dropout0.1，使用RoPE注意力。`Encoder:314–318`的mask只是有效token的外积，没有三角因果mask，因而是有效文本全上下文，不是按未来音频逐帧在线预测。LayerNorm在通道轴，不是此编码器中的BatchNorm；源码包含dropout与RoPE cache，不能把“没有噪声输入”写成全部训练状态下确定/无状态。

人物路径有条件：实际构造函数参数`n_spks>1`才建speaker embedding、拼入每个token hidden；调用者传入的是顶层n_spks。嵌套encoder配置虽列`n_spks:1`，**不能据此认证实际数据/运行一定单人或多人**。这也不是native person30固定one-hot经过任意新头后的同一输入接口。

## 同一μ_x，训练和生成如何变成μ_y

| 路径 | 展开来源 | 因果/监督范围 |
|---|---|---|
| 训练，固定`align_with_motion=true` | 调用者将真实mel与motion拼接，依据Y与μ_x的距离经`maximum_path`得到attn | 搜索处于no_grad、attn detach；**GT会改变离散对齐选择**，停止梯度不等于停止信息依赖 |
| 训练后的μ_y | `attn.T @ μ_x` | flow loss与prior可沿所选μ值训练encoder；没有通过离散搜索求导 |
| 推理 | `logw=DurationPredictor(detach(hidden))`；exp、ceil和length_scale后由`generate_path`展开 | 不读目标Y，用预测duration；会带入时长/边界误差，而不是免费复用训练GT对齐 |

`generate_path:29–41`对累计时长作sequence_mask差分，形成token区间。对于正常正有限duration且被覆盖的有效帧，attn每帧选一个token，所以μ_y重复该token的μ_x；padding/未覆盖位置由mask限定。这是**token区间内常值、边界可跳变**的基准，不是保证平滑的逐帧动作。μ_x本身可依赖整段文本，不能把“展开后常值”误解为不看上下文。训练MAS选择的硬区间同样不提供连续物理轨迹保证；本轮未审计其编译内核或运行输出。

由此，官方机制的可辨认内容是“文本全上下文的联合token表征 + 目标依赖训练对齐 + 推理预测时长展开 + 条件CFM”。v110则是已有对齐音频每帧raw Mel/HuBERT/person的仿射表示，经G hidden残差接入。两者目标对象、支撑、时序混合、对齐监督和推理信息不同。把前者改为native音频上下文网络，还会新增时序容量/参数/状态/算力；那是另一干预，不是v110 affine头或既有论文收益的直接移植。

## 监督路径与原代价不能混写

`TextEncoder:407–408`先`x_dp=torch.detach(x)`再预测logw。因此duration loss可更新duration head，但**没有经该支路直接更新共享文本encoder、μ投影或speaker embedding**；这些参数仍可经prior/CFM的其他路径更新。MAS的GT时长标签与detach的梯度隔离是两回事，不能称无监督时长，也不能把duration loss当μ encoder直接监督。

默认`motion_prior_loss=true,prior_loss=true`时，prior对拼接后的mel+motion残差求平方和，再除有效帧数乘`self.n_feats`（声学通道数），不是joint总通道数。这里是明确的源码尺度；没有声称bug、作者实际训练权重已认证或应改分母。它与native完整九项、192分母不是同一risk，移植数值权重不能靠名字相同成立。μ是联合坐标预测，也不是联合协方差或协调证书。

v111已复用E-102弱均值收益/幅度退化，本轮不重做；v110独立head优化器与固定接收端替换控制继续作为未实施定义保留。上述官方source事实没有提供新的native对照，不能推翻E-102/E-127/v26、I/AT或旧尺度/rollout/phase/OT负结果；不能据token常值均值声称减少jerk、恢复幅度、提升表情自然度或全身协调。

## 本轮结论、资源与唯一下一

减少了三项歧义：官方μ的时间轴与上下文明确；训练GT-MAS与推理duration的输入依赖分开；duration detach及prior分母揭示了不能直接移植的监督/尺度。**这条方法线现已完成固定源追踪并关闭，不再跟进更多μ接口/预测器/准备版本。** 原论文联合生成收益仍保留在v109，未复制为native收益；完整192预测性、固定G效应、自然度、协调与所有旧unknown计数不清零。

继承1310条绑定（1270+40，重复顺序保留），新增3官方blob及配置核验。研究计算、实验准备、LAN传输各0秒；3次官方源码获取/本机文本材料化非零，未完整计时，另列为原文准备而非研究计算。无本机/远端模型、数组、GT、权重、AD、拟合、优化器/更新或质量调用，无新预算；不运行任何旧claim。完整原九项、I/AT各755、v5回归1115/1039/1268、17340 costs/30core及全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。自然度NOT_MEASURED、coordinationNOT_ESTABLISHED、原neural最后RNG/flags、IO11/observer、旧退出/资源/STOP/claim保持；默认推理、用户代码和Git不改。

**唯一下一 ONE_POST_MU_NATIVE_CAUSAL_HYPOTHESIS_SELECTION**：转向独立native机制发现。只用既有合法干预/质量摘要，围绕“原九项risk改善为何未转移到完整生成的姿态/幅度/表情/协调”提出至多三个与已关闭配方不等价的具体解释，每项必须给直接观察、竞争解释、可证伪结果和最小新增信息；排除本轮已关闭μ迁移、已完成v100/v106一般综合和已有完整rollout工程。一次选出一个未完成且能区分解释的工作单元，不能再建泛化文献名称链、代理拟合或准备队列。若三项均被旧结果覆盖，则明确记下各自反证并选一个有新增原始证据可核验的独立问题，不以无准入方案停止研究。任何新实验仍须先完整冻结现有授权、固定主机原限额、样本/步数、所有质量代价与STOP/恢复退出；旧余额不是预算。
