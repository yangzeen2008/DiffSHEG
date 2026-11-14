# C-010：v4真实恢复、状态分项及loss接线零更新验收通过

本轮按[分项状态记录实现后的唯一执行项](2026-11-02-c010-zero-state-observer-implementation.md)，执行一次独立v4 owner。同E9/Adam1510、已开放val index0、原train模式/GT桥/dropout，两臂各1次根前向和1次原损失计算。**验收通过，更新为0；不代表训练准入或质量改善。** 未重试，也未重跑旧套件或CPU完整依赖检查。

[worker原收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v4/worker_result_v1.json)为PASS_REAL_ZERO_UPDATE_RESTORATION_WIRING_ONLY；[owner原收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v4/owner_result_v1.json)为OWNER_CLOSED_ZERO_UPDATE_ONLY，子进程exit0。[独立元数据回读](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v4/acceptance_readback_v1.json)核对已保存逐键摘要，不再次打开checkpoint或研究输入。

## 实际状态证据

A_nine和B_four均恢复相同父模型、完整原Adam与moments、参数布局及恢复后RNG。每臂前后552条命名参数记录、2777条Adam类型树记录完全相同，梯度缓冲为空，Adam步数仍1510。2777包含容器及参数组记录，不是2777个tensor；552为命名参数条目，不作额外独立性声明。两臂前快照、后快照分别完全相等，原train标记及BN配置保持。

每臂8个缓冲中，实际恰有6项变化：

- encoder_exp.hubert_encoder.1的running_mean、running_var、num_batches_tracked。
- encoder_ges.hubert_encoder.1的同三项。

两处BN各实际调用1次，计数均3010→3011；统计有限、方差非负，形状/dtype/device不变。两个PE.pe缓冲保持不变，无其它缓冲变化或增删。两臂均在记录后精确恢复全部8项缓冲到各自前向前字节，并保存[各臂局部收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v4/)。

这直接确认**本次v4的整体状态变化来自BN运行缓冲，参数/Adam未变**，支持v3整体state_dict不变断言不适用的解释。v3本身没有逐键观察，仍保留原STOP，不把本轮证据回填为v3实测或把旧失败改为PASS。此次只观察正常完成路径的缓冲回滚，没有故障注入验证异常回滚；也未重算BN统计递推。

## 配对随机流与损失选择

两臂实际RNG往返检查均通过，固定种子前后随机流摘要逐值一致。全部原九项损失值及原总值完全相同；A返回原总tensor对象，B返回原四项选择形成的新标量对象。元数据回读用原分项顺序和逐次FP32舍入核对了两个标量和式，不构造模型或反向图。

| 本固定窗口 | A_nine | B_four |
|---|---:|---:|
| 原九项总值 | 225.4615936279297 | 225.4615936279297 |
| 被选择的标量 | 225.4615936279297 | 214.99131774902344 |
| 根前向 / loss图 | 1 / 1 | 1 / 1 |
| backward / VJP / optimizer.step | 0 | 0 |

**两个选定标量的大小不能用来判胜**，因为它们包含的项不同。这是loss标量选择与恢复配对的真实接线证据；未执行反向，不能声称实际梯度连通或更新行为已认证。没有生成新动作，也没有固定风险或质量评分，仍不能区分训练不足与目标组合不匹配，更不能证明FM原理必然抖动。

## 有界运行与保留

worker47.235秒，owner48.921秒，未越过原worker150秒/owner180秒含清理限额。实际总2次根前向、2次loss图，反向/VJP/更新/采样/评分/checkpoint写入/被禁操作尝试均0。

实际打开原父checkpoint、两份已开放条件/标签NPZ及四份统计数组，共7个选定载荷路径；这是预定范围的真实读取，不能记成载荷0。无IO拒绝，53份归档源码哈希与原协议匹配。22份原始运行/局部JSON和文本收据、v4源码/observer及全部旧绑定已保留；输出目录无TAR/NPZ/NPY/PT/PTH模型或动作文件。旧v1/v2/v3失败和STOP、旧评分及论文稿保持。

28840、27268、16984三个原创建时间绑定的所属进程均退出。退出后RTX4070 SUPER已用1102 MiB、空闲10896 MiB，约1.1 GiB背景占用；未保存精确RSS/CUDA峰值，不补造。没有后台队列、自动恢复或自动启动下一批。[本轮交接](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v4/final_handoff_v1.json)。

## 下一唯一非训练项

恢复、状态观察、配对RNG与loss标量选择的这次固定验收已完成，不再重跑此检查。下一只实现并静态审阅**全网络对照的联合质量决策层**：沿用原五核心收益门、全部物理成本严格不退化及种子内/源间等权汇总，分别保留A/E9、B/E9、B/A；全网络结构保护标为NOT_APPLICABLE_FULL_NETWORK_PHYSICAL_COMPARISON_ONLY，不误用旧小头168维保护门、不放宽容差、不新增总分。原真实后端目前只产物理指标，该决策层缺口已在既有接线/可行性记录明确，不重复旧评价研究。

下一项仅CPU源码实现/静态接线，不启动训练、模型前向、采样或新评分，不读取封存输出。完整训练预算/停止协议、checkpoint重放、真实梯度连接和整网联合质量均未认证；原训练run仍禁用，规格training_authorized=False。后续正式训练仍不由本次“继续推进”或零更新PASS自动授权。
