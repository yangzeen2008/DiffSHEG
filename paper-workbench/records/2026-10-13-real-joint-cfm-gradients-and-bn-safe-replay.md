# R-2026-10-13-106：真实联合CFM梯度与BN安全重算

关联 **E-264 / E-265 / D-217**，承接[E263真实训练字段补齐](2026-10-13-training-inference-contract-and-real-train-fields.md)。本轮已运行真实E9模型、正式联合训练损失和GPU参数梯度；没有优化器更新、长训练或封存输出读取。状态：**两例完整CFM梯度复核PASS；重算buffer隔离PASS；原完整RK4/滚动组合梯度门槛仍0/2**。这是作者自检，不是独立复核或动画质量准入。

## 真实检查的范围与结果

固定E175四个训练来源（Wayne114、Scott104、Solomon81、Lawrence87）的第一窗，batch4×34×192，seed263123。E9权重完整文件SHA、encoder内容哈希和源闭包重新核验。cold和known20各在独立GPU进程中执行普通图与nonreentrant重算图，使用同一条件、连续随机flow time、噪声目标、Dropout随机状态和初始BN buffer；train模式开启。known20使用原0.02标准化GT前缀增强，这个oracle诊断条件不能作为正式推理条件或真实自历史验证。

直接调用原`DDPMTrainer_beat.forward`与`backward_G`，保留向量场、手势速度/加速度/jerk/topk尾部、全表达速度/加速度/jerk和使用实际sem的x0 Huber项，全部9项生效。用原类`__new__`初始化这些方法实际读取的属性，避免构造WandB/优化器；没有替换网络、损失或编码器，没有调用update、裁剪或赋值参数.grad。

| 条件 | 比较参数张量 | 有限梯度 | 非零梯度 | 普通/重算逐位一致 | 最大绝对差 |
|---|---:|---:|---:|---:|---:|
| cold | 552 | 552 | 550 | 552 | 0 |
| known20 | 552 | 552 | 552 | 552 | 0 |

上表在原重算与隔离buffer重算两轮均成立；每轮内部比较的是实际梯度数组，不是仅比较范数。完整预测、原CFM随机目标与flow time、9项损失也逐位/逐值一致。两轮之间不宣称导出的完整原始梯度数组可重新比较，因为原始梯度未导出，只保存逐参数检查结果和执行源码身份。

cold的两个零梯度张量正是表达/姿态`prefix_context_embed.0.weight`：前缀context和known标记均为零，第一层权重无有效输入，因此零梯度符合契约。prefix张量cold梯度也为0；known20参数均非零。不能把所有条件下“每个参数必须非零”作为统一门槛，更不能从梯度非零推导模型质量达标。

每case普通图实际joint/audio/expression/gesture各1次，重算图各2次；每个worker共3次真实联合网络调用。四个成功worker合计12次联合调用，没有用合成计数替代forward hook观测。

## 实测发现并修复了BN重算状态问题

E264普通train图使表达和姿态两支HuBERT编码器的BN counter各+1；直接checkpoint重算使各+2，running_mean/var也额外变化。尽管参数梯度完全相同，模型运行状态并不相同。诊断结束时恢复B0能保证本轮零更新，却不能作为正式训练重算的buffer等价实现。

E265在复核执行器中修复：只在真实重算阶段使用公开`torch.func.functional_call`，同一真实模型、同一参数对象和前向实现，配以独立克隆的起始buffer。重算更新发生在临时buffer上，返回后真实模块仍保留首次前向的主buffer。重算上下文使用finally恢复标志；源模型/训练器源码及默认生产路径未改。

真实GPU两例复核确认，修复后主模型BN counter都只+1，**所有主buffer的数值与普通图逐位相同**，552参数梯度继续逐位一致。每次诊断最后再恢复原B0，完整参数+buffer哈希回到`47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`。这个实现目前仅用于本轮复核执行器，尚未接入正式训练或原滚动组合运行链。

## 成本与资源事实

| 实现 | 条件 | 图 | 同步前向+损失+梯度秒 | 该pass峰值allocated MiB |
|---|---|---|---:|---:|
| 原重算 | cold | eager | 1.392129 | 1284.324 |
| 原重算 | cold | nonreentrant_recompute | 0.290751 | 1284.324 |
| 原重算 | known20 | eager | 0.724848 | 1284.324 |
| 原重算 | known20 | nonreentrant_recompute | 0.297737 | 1284.324 |
| 隔离buffer重算 | cold | eager | 0.752626 | 1284.324 |
| 隔离buffer重算 | cold | nonreentrant_recompute | 0.300674 | 1289.682 |
| 隔离buffer重算 | known20 | eager | 0.705451 | 1284.324 |
| 隔离buffer重算 | known20 | nonreentrant_recompute | 0.328976 | 1289.682 |

计时包含真实trainer.forward/backward_G和functional autograd.grad，排除权重加载/哈希、CPU梯度复制、数值比较与清理。每case先普通图后重算，普通图含首调用内核开销；重算数值更短不能证明重算加速，不能用这些数值宣称公平吞吐或长期显存收益。普通峰值约1284.324MiB，安全重算约1289.682MiB；保留实际额外buffer成本，不宣称显存下降。

E264两worker外层51.313秒，树RSS峰值2967695360字节；E265两worker外层50.360秒，峰值2979827712字节。每轮预冻结owner600秒、worker180秒、watchdog200秒、RSS6GiB、CUDA allocator6GiB、输出32MiB。沿用真实Windows Job归属、父QPC墙钟/树RSS轮询、STOP与kill/cleanup机制，Popen原句柄及Job均物理关闭，Job为空。CUDA为allocator限制，RSS为父轮询检查，不冒称OS硬物理显存/内存隔离。

初次E264在导入阶段因空项目namespace缺`__spec__`而失败，尚未加载网络权重/forward；原日志和失败终态保留。r2仅补正常包spec元数据，继续使用完整真实源码；未改损失/容差/预算。首次失败所属进程/Job也已回收。E265是针对已观测BN差异的新修复验证，不是覆盖E264成功结果或自动重试旧失败。

## 对论文与后续的意义

这一步证实在完整实际训练输入上，核心联合CFM损失的真实参数梯度可稳定复算，同时消除了复核执行器中一个真实的BN状态副作用。它不能说明GT姿态/接缝抖动根因已经定位，也不证明稀疏滚动辅助目标有效。

原E161/E163任务要求original train VJP与完整RK4/50四活动窗eval rollout VJP的工程组合，并与独立8终点梯度参照核验；本轮cold/known20不是该任务的cold_start/self_history滚动两例。原失败、0/2、engineering_uniform_eighth_v1仅工程配方等边界保持。下一项先CPU核对本轮完整CFM与原组合器train分支的输入/RNG/恢复契约，定位旧联合等价门的实际分项后再冻结真滚动图检查；不从梯度范数、已有val分数选lambda或正式训练容差。

默认RK4/50、训练NO_GO、质量NOT_EVALUATED、formal_margin=NOT_SET，论文正文未改。原件：[E264原重算真实终态](../../logs/e264_real_cfm_gradient_pair_20261013_r2/actual_outcome_v1.json)、[E265隔离buffer真实终态](../../logs/e265_state_safe_cfm_gradient_pair_20261013/actual_outcome_v1.json)、[作者回执复核](../../logs/e265_state_safe_cfm_gradient_pair_20261013/author_review_v1.json)、[安全重算执行器](../../assets/probe_e265_state_safe_cfm_gradients_v1.py)、[下一项滚动图桥接设计](../../logs/e265_state_safe_cfm_gradient_pair_20261013/next_rollout_gradient_bridge_design_v1.json)、[初次失败终态](../../logs/e264_real_cfm_gradient_pair_20261013/actual_outcome_v1.json)。
