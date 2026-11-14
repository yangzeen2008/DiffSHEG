# E160：单一工程组合的CPU零更新反向等价与GPU成本协议准备

记录：R-2026-10-10-002；实验E-160；决策D-107。承接[E158八例诊断](2026-09-28-rollout-stage0-tail.md)及[后续设计审查](../../logs/rollout_tail_remote_20260928/next_step_design_review.md)。用户要求继续推进后，本轮落实有界本地工程准备。状态为 **PASS_CPU_SYNTHETIC_COMBINATION_ONLY；真实GPU执行器尚未准备或准入，正式训练权重未选择**。

本轮只构造微型合成CPU模型和完整合成Adam状态；没有加载研究检查点、原音频、LMDB或封存/保留输出，没有初始化CUDA、连接服务器、执行任何优化器更新或保存训练候选。已有E154–E158归档未覆盖。

## 具体落实的执行与恢复契约

新增[梯度组合工具](../../utils/rollout_gradient_combination.py)，复用已有`isolated_model_state`、原`run_stage0_rollout`以及八项`compute_rollout_objectives`，没有另写采样器或修改旧冻结实现。

采用设计审查中明确区分的**两次分支VJP**路径：

1. 从参数/完整Adam/缓冲B0及固定RNG起点，在train模式计算原损失；先消费这一图的参数VJP，记录post-original缓冲B1并释放图。
2. 恢复B0；在eval模式构建完整RK4/50、四活动窗的自身历史图；八终点固定加权成一个标量，只求一次参数VJP。
3. 按参数名字和顺序相加两个分支梯度。保留未连接`None`与连接但数值为零的区别，排除系数为零的图连接；不赋值`.grad`、裁剪或调用`optimizer.step()`。
4. 零更新执行最终恢复B0、模型、完整Adam、混合子模块模式、分支标志以及Python/NumPy/Torch CPU随机状态。异常时恢复并拒绝；仅复制数值变化的张量，避免因另一个参数失败而给未变buffer增加version。

工具明确限制CPU float32/float64及64MiB小模型状态快照。外部尚未消费的图不在该API契约内；tensor version不能通过拷回数值回退。它不是E9/GPU检查点执行入口，不能直接交给真实检查点来宣称已完成GPU准备。

## 固定工程配方与科学权重的边界

唯一配方为`engineering_uniform_eighth_v1`：`original_total`系数1，八个终点各系数`1/8`。这是输出前冻结的二进制可精确表示算术夹具；没有根据E158范数、cosine或观测改善选择lambda，**不是已选正式训练目标或稀疏频率**。原CFM与手势/面部高阶导数的真实尺度差异、多解收缩、脸部/手指保护和质量容差仍待单独预注册。

合成original标量使用train BN、非零dropout和三个RNG流，不冒称真实trainer的`final_loss`。场仅两个通道、7项参数张量、11个参数元素；其输出展开为192维小幅合成轴角/表情，随后调用现有八个物理终点目标。Adam的1510步及moment张量手工填入，只作完整状态保持夹具；本轮并没有1510次合成更新。

## CPU结果与保存证据

[输出前冻结协议](../../logs/rollout_gradient_combination_cpu_20261010/audit_v2/protocol.json)绑定最终工具、审计脚本、测试及依赖源码。协议SHA256为`06d629ca11d5a94778ac75d1acf5ba96a6daf32f27fb4457998a00dd63c0f7b4`。CPU单线程，seed144123；cold空历史与self图外无梯度warmup均保留，活动窗完整反传，关闭后处理。严格逐坐标容差为`rtol=1e-9, atol=1e-8`。

| 合成案例 | 加权路径场调用 / 参数VJP | 独立分量参照场调用 / 参数VJP | 两路径总梯度最大绝对差 | 状态/输出/入口与B1 |
|---|---:|---:|---:|---|
| cold_start | 1600 / 2 | 7200 / 9 | 7.276e-12 | 全部通过 |
| self_history | 1800 / 2 | 7400 / 9 | 7.276e-12 | 全部通过 |

以上场调用包括checkpoint初始前向与重算，不含每路径的一次合成original train前向；两次VJP是original一次加weighted-rollout一次，参照为original一次加八终点独立VJP。初始前向分别800/1000调用。两种模式的参数、buffer、完整Adam、RNG、混合模式、标志及空`.grad`均恢复；两路径输出和实际入口逐位相同，B1相同且确实不同于B0。

每模式的original、weighted-rollout和total各比较10个实际连接参数元素，共60个坐标比较；未使用的参数保持`None`，显式连接零参数保持零张量。original梯度两路径差0，weighted-rollout和total最大差均为7.276e-12。计数是重复图的工程坐标比较，不是独立科学样本。

[19项相关测试](../../tests/regression/rollout_gradient_combination_checks.py)通过，19.371秒；[最终原始终端日志](../../logs/rollout_gradient_combination_cpu_20261010/regression_final_v2.log)已保留。覆盖逐参数比较而非仅范数、None/零区别、零系数与精确抵消、完整Adam/已有grad拒绝、非有限值、BN/dropout/RNG恢复、错误参数/Adam/grad回滚、checkpoint重算异常和ambient `no_grad`/假图拒绝。负控制直接确认：合成train BN前向后先恢复buffer再延迟反向会触发inplace version错误；这只证明该合成例的风险，不升级为已有E158实现错误。

单独[CPU审计汇总](../../logs/rollout_gradient_combination_cpu_20261010/audit_v2/summary.json)21.015秒，[原始合成参数梯度](../../logs/rollout_gradient_combination_cpu_20261010/audit_v2/raw_synthetic_gradients.json)与[成员清单](../../logs/rollout_gradient_combination_cpu_20261010/audit_v2/manifest.json)已保存。后续[模型外归档回读](../../logs/rollout_gradient_combination_cpu_20261010/independent_cpu_archive_review_v2.json)的61项检查核对文件/源码hash及全部60个梯度坐标；它是JSON一致性回读，不是独立重新执行autograd或恢复完整研究模型状态。CPU墙钟及场调用不构成真实E9训练吞吐或GPU等价证明。

首次通过的audit_v1及18.702秒测试日志保留。随后给两组测试补充线程数恢复，避免影响全套后续模块；仅重跑本模块，并在新audit_v2目录重新绑定最终源码、重新审计，未覆盖v1或改变工具配方/容差。

### 初版夹具失败与修正

首次完整图测试的cold/self两格未过严格双精度门槛，cold梯度最大差1.835e-6。输出、状态和B1仍相同；定位到合成double参数接收采样器默认float32初态，前缀规范化按初态dtype把跨窗条件转回float32。修正仅在合成rollout建图期间将默认dtype统一float64，`finally`恢复调用者默认dtype；未改生产采样器，也未放宽1e-9/1e-8阈值。

[开发失败回执](../../logs/rollout_gradient_combination_cpu_20261010/development_failure_receipt.json)保留观察到的终端结果摘要及cold定位。初版源码没有独立快照，该回执不冒称可重新执行的完整原始旧夹具归档；这也不是本项目生产模型精度bug的证据。

## 待真实GPU检查的明确设计

[成本协议草案](../../logs/rollout_gradient_combination_cpu_20261010/audit_v2/gpu_cost_protocol_draft.json)为`DRAFT_NOT_EXECUTABLE_NOT_ADMITTED`。固定Scott/144123的cold及self两个位置，串行；同E9完整Adam1510步、epoch10、CFM batch4及同原损失，仍零更新。建议每例1800秒、总3600秒；RSS32GiB、CUDA allocated32GiB、CPU梯度存储8GiB、启动空闲显存34GiB，无自动重试或扩时。

组合路径拟含普通parity800/1000调用，加权checkpoint前向及反向1600/1800调用，因此暂列guard cap为cold2400、self2800，另一次CFM前向在guard外。这些只是需要真实E9核验的设计计数；本轮CPU的观测不保证CUDA大模型同样计数、峰值或速度。

草案**没有**GPU可执行runner/父进程硬看门狗、新冻结传输包、真实GPU容差或完整梯度验证模式。它不包括新八次独立VJP参照；如果要求真实逐参数参考，须另计预算重新产生transient reference，不能从E158旧摘要声称已有raw-gradient恒等证据。失败不得缩成4/8步、detach历史或换batch让原名义配方通过。

同日E159修改了当前`datasets/beat.py`、`runner.py`、`trainers/ddpm_beat_trainer.py`并新增eval helper。[旧68份源码对照](../../logs/rollout_gradient_combination_cpu_20261010/audit_v2/prior_frozen_source_verification.json)如实报告这三项变化；不能称旧68源码全部保持，也不能直接复用E158旧冻结payload。历史归档保持，未来GPU执行必须绑定E159及本轮最终源码与输入协议。

下一项仍是完善唯一GPU工程检查的新执行协议、准入与预算；CPU通过仅关闭“该两分支组合在已检合成场不等价”的工程疑问。正式训练lambda、频率、质量容差、一步干预及后续pilot均未冻结或执行，不自动开始训练。
