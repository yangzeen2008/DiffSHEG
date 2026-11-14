# C-010 对偶观察首次真实尝试：恢复后资源门STOP，独立v2准备但未重跑

2026-11-07。用户“继续推进”承接[已经收束的一次真实零更新观察](2026-11-07-c010-antithetic-one-shot-bridge.md)：固定E9／Adam1510、训练bank16、完整九项、最多8次根前向／8次整网VJP／0更新、1200秒总额及原资源保护。本轮据此执行这一次有界观察，没有撤销禁止追加训练的要求。

**结果为STOP，未进入第一个观察根前向或VJP。** 原E9／Adam已实际加载与恢复，不应把“观察前向0”写成“没有加载真实模型”。未得到对偶估计器的实际方差或Adam方向结果。

## 实际运行及退出证据

[本次范围与签发源码绑定](../../logs/c010_antithetic_activation_20261107_single_v1/contextual_zero_update_scope_v1.json)、[真实激活记录](../../logs/c010_antithetic_activation_20261107_single_v1/activation_v1.json)、[已消费的独占owner claim](../../logs/c010_antithetic_activation_20261107_single_v1/exclusive_owner_claim_v1.json)、[终止记录](../../logs/c010_antithetic_activation_20261107_single_v1/attempt_terminal_v1.json)均保留。[执行脚本](../../assets/run_c010_antithetic_current_once_v1.py)不重试。

[owner原始结果](../../logs/c010_antithetic_observation_real_20261107_single_v1/owner_result_v1.json)为STOP，三个登记身份全部退出，清理错误为null。[真实worker原始trace](../../logs/c010_antithetic_observation_real_20261107_single_v1/worker_stdout.txt)显示停止于已绑定观察主体第216行的budget.check(preflight=True)，原因为Resource admission floor: GPU_free_bytes。该行在observation目录创建、计数ledger创建及全部根前向／VJP派发之前；实际observation目录不存在。

| 实际记录 | 数值及解释 |
|---|---|
| 装载前GPU空闲 | 10973347840字节，10.2197 GiB，初始10 GiB门槛通过 |
| 装载前主存可用／磁盘空闲 | 21.0298／109.7371 GiB；仅为该次准入时点 |
| owner监督段／签发后到终止 | 21.64／22.25秒，不是VJP吞吐 |
| 最大采样子树RSS | 3261616128字节，3.0376 GiB；不是九项图峰值，也不是连续采集的绝对峰 |
| 退出 | 3/3登记身份退出，无后台队列 |
| 观察根前向／VJP／更新 | 0／0／0，前两项由绑定源码与trace停点派生；更新始终禁止 |
| 新动作／质量评分／对偶方差或Adam方向 | 均未发生 |

原owner的forward／VJP字段为null：失败发生在worker观察结果发布之前。**原始null保持不改**；另存[派生回读](../../logs/c010_antithetic_first_stop_readback_CPU_20261107_v1/readback_v1.json)，明确0来自源码／trace停点，不冒充原生运行计数器测量。[回读脚本](../../assets/summarize_c010_antithetic_first_stop_v1.py)只读取JSON、源码和trace，没有再次加载模型、数组或查询GPU。

## 实际到达的恢复状态及边界

[原恢复回执](../../logs/c010_antithetic_observation_real_20261107_single_v1/setup/A_nine/parent_restoration.json)四项与既有锚点相同：model、parent_adam、trainable_layout、rng_after_restore。实际trace到达冷恢复上下文yield后的观察函数，表明源代码中的父点认证谓词已返回；但完整ParentAuthenticator回执尚未序列化为独立结果，不能补写一个“已保存”的认证证书。

既有bank与训练统计白名单、归档来源和完整Adam恢复路径实际运行；退出时没有保存完整IO打开清单或CUDA allocator峰值。因此不补造访问次数、恢复后具体GPU空闲字节或新的图资源估计，原字段保持其真实边界。全部15份冻结runtime源码运行前后摘要一致，没有现场修改原运行代码。

## 停止原因是检查阶段错误，尚不是九项图容量结论

初始10 GiB GPU空闲、16 GiB可用主存门槛用于**装载前准入**。恢复模型／Adam会消耗这些资源；原worker在恢复后、进入观察前又执行了一次带同样free-floor的准入检查。实际停止在第二次GPU_free_bytes检查，没有执行九项图，不能据此说九项图OOM或机器一定不够，也不能保证修正后图一定能装下。

恢复后仍须保留RSS≤12 GiB、CUDA allocated≤8 GiB／reserved≤9 GiB、输出配额、STOP及原时间限额；不能把门槛错位解释为可以放宽这些运行上限。恢复后精确空闲量没有保存，当前只知道该次检查未通过，不估算它的实际数值。

## 修复候选与独立v2入口，尚未运行

[唯一阶段修复](../../assets/c010_antithetic_post_restore_phase_v2.py)在私有派生体中只将恢复后的budget.check(preflight=True)改为budget.check()。原装载前准入门和所有运行上限不变；反向掩蔽后原数值／九项／事务／规约AST保持，原v1文件不修改。

[4项新增CPU检查](../../tests/regression/test_c010_antithetic_post_restore_phase_v2.py)、[回执](../../logs/c010_antithetic_post_restore_phase_CPU_20261107_v2/fixture_result_v1.json)通过：用假遥测复现旧门槛失败；修复后在符合运行上限时到达合成adapter并主动停止，未建立图；装载前准入仍拒绝不足的free资源；装载后RSS／CUDA／输出上限和STOP仍拒绝；公开候选入口无激活／重试能力。此阶段未导入Torch、无GPU查询或模型／VJP，不重跑18／15／11／10项旧套件。

[独立v2桥](../../assets/c010_antithetic_one_shot_bridge_v2.py)与[入口](../../assets/c010_antithetic_one_shot_entry_v2.py)只改变新尝试身份、额外源码绑定和candidate child路由；桥的其他节点反向掩蔽后与原版相同，冷child主体AST不改。新的[执行合同](../../logs/c010_antithetic_one_shot_CPU_20261107_v2/execution_contract_v1.json)和[准备回执](../../logs/c010_antithetic_one_shot_CPU_20261107_v2/completion_v1.json)已保留，科学合同、8／8／0和1200秒完全不变。

**v2没有激活目录、claim或真实运行根，本轮没有重试。** v1的STOP、部分文件、激活与已消费claim全部保持；不能复用v1身份。下一步仅以独立v2范围执行修复后的同一有界零更新观察，不再追加同类准备检查，仍不训练、不生成／评分或打开封存输出。

## 签发前的独立小错误

在实际激活文件和claim生成前，签发脚本曾把Markdown方案引用交给仅接受py／JSON的绑定函数而停止。该时点没有激活文件、claim或运行根，原错误另存[签发前STOP](../../logs/c010_antithetic_pre_issuance_stop_20261107_v1.json)；修正引用记录后才发生上述唯一一次真实owner启动。这不是两次真实观察，也没有把已消费的尝试自动重试。

本次没有产生新的抖动根因、训练充分性或目标失配证据。C7与直接尺度补偿路线、原质量／全部代价、v4及既有STOP均保持。
