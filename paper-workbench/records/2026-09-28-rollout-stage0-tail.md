# E158：剩余五例完整滚动诊断与跨批次八例复核

- 记录：R-2026-09-28-001；决策：D-105；承接[E157完整单例桥接](2026-09-27-rollout-stage0-fullcase-replay.md)。
- 当前状态：**PASS_CROSS_BATCH_EIGHT_CASE_DIAGNOSTICS_ONLY**。最终验收通过，新增五例，跨批次覆盖8/8；优化器更新0，质量未准入。
- 目标：补齐五个不同的预定案例；与E154两例cold及E157重放的一例self联合核验八例。E157不重复计算新增覆盖，不声称单轮八例连续执行。
- 优化器更新0；没有训练、权重选择、默认更改或封存数据读取。

## 冻结范围

顺序为Scott/244123/self、Lawrence/144123/cold、Lawrence/144123/self、Lawrence/244123/cold、Lawrence/244123/self。模型仍为E9、完整552参数张量及Adam step1510，CFM评估epoch10，完整RK4/50、batch1、禁后处理。每例计算原CFM/原总损失和八个终点目标的独立梯度，保留十分量、45对关系及None/零的区别。

单worker、五个隔离子进程串行运行；每例含加载、保存和验核最多1800秒，聚合7200秒。剩余不足1800秒不启动下一例，任何失败停止，不自动重试或延期。最多44200次guard field calls，另有五次batch4 CFM forward及十次CFM参数VJP。资源上限为32GiB host RSS、32GiB CUDA allocated、8GiB梯度bank。

[冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/protocol.json) SHA256 `6051b03994875a8ebb05c789ade92744a4fffbb0725dc075a683f67ba0456b6b`，绑定12份运行依赖和24份历史证据。E154的68份源码、E155六份、E156五份及E157九份依赖在启动前核验保持。新增[准备器](../../assets/prepare_v5_rollout_tail.py)、[执行器](../../assets/run_v5_rollout_tail.py)和[复核器](../../assets/verify_v5_rollout_tail.py)，旧源码未修改。

## 启动证据

41项CPU联合检查通过，71.128秒：协议19、runner10、verifier12，含完整合成cold/self RK4/50、预算/失败停止、物理复算、历史身份及跨批次聚合正负控制。见[测试回执](../../logs/rollout_tail_remote_20260928/cpu_checks_receipt.json)。回执是已观察终端结果的摘要，不是完整原始日志。

服务器预检RTX4090系统报告49140MiB、空闲48509MiB，无GPU计算任务；E9完整hash保持。独立目录`/root/autodl-tmp/diffsheg_e158_tail_20260928`。140文件传输包校验及远端默认验证通过，[启动回执](../../logs/rollout_tail_remote_20260928/launch_1790526369628811700_result.json)已保存。外层监督进程包含本轮进程组清理；确认子任务退出后才写完成回执。

## 启动时预声明的验收范围

以下保留启动时的验收约定；最终执行与复核结果见后续章节。

五例均通过远端逐例复核后，回传归档，独立本地复算全部物理指标，重新检查四组同种子共同帧与实际入口历史逐字节身份、四组同模式跨种子距离，以及每clip/seed/mode完整梯度尺度和45对关系。复核成功仅证明诊断完整性；两个片段和重叠窗口不是独立泛化样本，也不是模型质量改善或大批量训练准入。

## 最终结果与计数口径

结果为 **PASS_CROSS_BATCH_EIGHT_CASE_DIAGNOSTICS_ONLY**，五例新增、原三例桥接后为八个不同预定案例，所有层级零失败；优化器更新0，质量仍为`NOT_EVALUATED`。执行时间2026-09-28 00:26:09至2026-09-28 01:50:08（北京时间）。每例worker及其拥有的进程均已退出，owned process cleanup已确认；这只声明本轮拥有的进程组清理，不把共享GPU上的其他进程混同为本轮任务。

| 复核层级 | 检查数 | 物理数值比较 | 科学摘要数值比较 |
| --- | --- | --- | --- |
| 聚合顶层（含原两例cold重算） | 2022 | 500 | 不另列 |
| 五个新case嵌套复核合计 | 6912 | 1154 | 不与旧例做同值要求 |
| E157 bridge嵌套复核 | 3162 | 218 | 665 |

顶层和嵌套检查分别报告，**不把顶层数称为包含全部嵌套断言的总数**，也不把复用旧数据计为新观测。E157重放原self作为桥接，新增案例数仍为零；本轮新增五例，总覆盖8/8是跨批次联合覆盖，不是一次连续执行了八例。见[独立复核](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/remote_run_v1/independent_review.json)。

## 五例全程成本

| 案例 | 评估器秒 | 含验核/封存每例秒 | 八终点VJP秒 | VJP占比 | guard calls | host RSS GiB | CUDA allocated GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2_scott_0_26_26/244123/self_history | 998.282 | 1011.519 | 842.061 | 84.35% | 9000 | 13.183 | 3.277 |
| 4_lawrence_0_108_108/144123/cold_start | 972.466 | 985.809 | 831.122 | 85.47% | 8600 | 13.397 | 3.276 |
| 4_lawrence_0_108_108/144123/self_history | 1013.805 | 1027.169 | 855.257 | 84.36% | 9000 | 13.519 | 3.277 |
| 4_lawrence_0_108_108/244123/cold_start | 979.604 | 992.806 | 838.020 | 85.55% | 8600 | 13.432 | 3.276 |
| 4_lawrence_0_108_108/244123/self_history | 1007.158 | 1020.196 | 849.140 | 84.31% | 9000 | 13.211 | 3.277 |

聚合父进程5039.335秒，外层监督5039.458秒，均在7200秒上限内；每例含验核与封存均在1800秒内。guard调用总计44200，另有五次batch4 CFM forward与十次CFM参数VJP；每例十项参数梯度、45对关系、25条阶段哈希链日志。

五例评估器时间合计4971.314秒，八终点VJP合计4215.600秒。不同worker中观测到的最大host RSS为13.519GiB，最大CUDA allocated为3.277GiB、reserved为3.357GiB，最大CPU梯度bank为6,241,688,960字节。这里取各worker观测峰值最大值，不是多个worker同时常驻。

每例诊断分别求十项参数VJP并做完整关系检查，其耗时不是训练step成本。固定线性组合可在同一rollout图中一次加权反向，但仍需完整RK4/50的checkpoint重算；不能把本表时间除以8或10估算真实训练吞吐。未来真实组合及优化器步骤、联合常驻与保存成本必须另测。完整字段见[成本JSON](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/remote_run_v1/final_cost_summary.json)。

## 同种子同帧与跨种子距离

| clip | seed | 共同30帧bitwise | 实际entry20帧bitwise |
| --- | --- | --- | --- |
| 2_scott_0_26_26 | 144123 | True | True |
| 2_scott_0_26_26 | 244123 | True | True |
| 4_lawrence_0_108_108 | 144123 | True | True |
| 4_lawrence_0_108_108 | 244123 | True | True |

四组cold提交`[30:60]`与self提交`[:30]`逐字节相同，实际self入口与cold`[10:30]`逐字节相同，最大差均为0。以下四组比较使用同模式、同物理帧的两种子；没有引入质量或坍缩阈值：

| clip | mode | 相对帧 | gesture all rad | 左手指 rad | 右手指 rad | face coeff | mouth/jaw coeff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2_scott_0_26_26 | cold_start | [0, 60] | 0.359525 | 0.342355 | 0.258584 | 0.127873 | 0.0778814 |
| 2_scott_0_26_26 | self_history | [30, 70] | 0.446534 | 0.450803 | 0.326663 | 0.127178 | 0.0722832 |
| 4_lawrence_0_108_108 | cold_start | [0, 60] | 0.415023 | 0.496887 | 0.329593 | 0.0972849 | 0.0391162 |
| 4_lawrence_0_108_108 | self_history | [30, 70] | 0.496803 | 0.630258 | 0.37043 | 0.101143 | 0.042779 |

非零距离只描述两个生成结果的差异，不能单独证明多样性合理、自然或质量改善。只有两个clip、两个seed，cold/self存在同物理帧重叠，不能当作八个统计独立样本。完整分组见[逐案例科学摘要](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/remote_run_v1/science_summary.md)及[JSON](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/remote_run_v1/science_summary.json)。

## 梯度初步描述与解释边界

以下范围是八个案例各自全参数组范数比的最小值至最大值，不是跨案例向量平均，也不是选择目标的排名。cosine计数对应每个终点分量与`original_total`在八例中的关系：

| 终点分量 | L2 / cfm_main 范围 | L2 / original_total 范围 | cos 与 original_total：正/负/零/None |
| --- | --- | --- | --- |
| gesture_pose | 0.00113194–0.00743663 | 0.00108769–0.00692419 | 8 / 0 / 0 / 0 |
| gesture_velocity | 0.00594957–0.0579624 | 0.00571699–0.0539684 | 1 / 7 / 0 / 0 |
| gesture_acceleration | 3.38524–19.7726 | 3.25291–18.4101 | 5 / 3 / 0 / 0 |
| gesture_jerk | 2515.73–13329.1 | 2417.38–12410.6 | 5 / 3 / 0 / 0 |
| face_reconstruction | 8.43714e-05–0.000234525 | 8.05148e-05–0.000218364 | 8 / 0 / 0 / 0 |
| face_velocity | 0.00286072–0.011087 | 0.00274888–0.010063 | 7 / 1 / 0 / 0 |
| face_acceleration | 1.62446–5.17135 | 1.56096–4.66928 | 6 / 2 / 0 / 0 |
| face_jerk | 1180.92–3827.51 | 1134.76–3455.91 | 6 / 2 / 0 / 0 |

全部45对关系在八例中的分组符号计数如下；每组360条关系是重复案例中的诊断关系数，不能当成360个独立样本：

| 参数组 | 正 | 负 | 零 | None |
| --- | --- | --- | --- | --- |
| all | 276 | 84 | 0 | 0 |
| audio | 270 | 90 | 0 | 0 |
| expression | 110 | 10 | 0 | 240 |
| gesture | 94 | 26 | 0 | 240 |
| other | 263 | 97 | 0 | 0 |

`None`保持未定义/无支持的原语义，不替换为0。量纲、导数阶数和CFM原辅助都会影响范数。本轮八例中，四个手势终点在expression组、四个面部终点在gesture组均报告`connected_tensors=262`、`nonzero_tensors=0`、`l2=0`；涉及这些零范数梯度的cosine为`None`。这是连接但数值为零的梯度摘要，不能据此断言计算图断连或将零梯度归因为detach；具体机制需源码及逐参数控制核验。真实控制项是`original_total`，`cfm_main`只是分解参照。原始norm/cosine可提示尺度悬殊或方向冲突，无法重建完整Adam及裁剪后的坐标级更新，也不能从跨seed相关性推断某个lambda的因果收益。**本轮没有选择lambda、稀疏频率、训练步长或质量阈值。**

原始GPU参数梯度向量与完整worker状态payload未保存，梯度仍是摘要/关系证据，状态不变仍是worker前后hash观测，不能升级成独立状态重演。全支持/接缝/段内、左右手指、表情、振幅及数值范围均保留在科学摘要；这些诊断并没有预先冻结“模型质量通过”的门槛。

## 归档与后续边界

- [本地归档核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/remote_run_v1/local_archive_verification.json)：50个文件，回传包SHA256 `a1113849e070c72765b02a127362352a9a35b9607c650351ac1349829d210880`；[原始包](../../logs/rollout_tail_remote_20260928/tail_results.tar.gz)、[成员manifest](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/remote_run_v1/results_manifest.json)均核验。
- [外层完成/清理凭据](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/remote_run_v1/process_completion.json)、[聚合父凭据](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/remote_run_v1/run/parent_receipt.json)、[聚合结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_tail_v1/remote_run_v1/run/result.json)均完成绑定；无超时、exit0，owned process cleanup确认。
- [运行后旧源码审计](../../logs/rollout_tail_remote_20260928/prior_source_audit_after.json)确认E154的68份、E155六份、E156五份、E157九份保持；本轮12运行依赖、24历史证据、原七份input/config/statistics及E9身份复核通过。

下一项仅列为`P1`：**单一组合的零更新反向等价/成本协议准备**。先完成配方定义、CPU逐参数等价和预算设计，再另行申请真实GPU零更新成本检查；当前不自动启动这项检查，更不启动训练。设计要区别诊断十次VJP、一次加权rollout VJP与是否真的一次总backward，并保留cold/self、完整RK4/50及状态恢复。后续若另获准做一步干预，只能用同E9/完整Adam/RNG的原训练对照与唯一候选；当前没有冻结或执行。见[下一步设计审查](../../logs/rollout_tail_remote_20260928/next_step_design_review.md)。

源码审查确认当前CFM没有activation checkpoint，未发现现有rollout重算模式错位；但未来不能让尚未反向的CFM图跨越BN buffer恢复而默认安全。备选是先消费original_total的一次VJP并保存post-CFM buffers，恢复B0后再做八终点加权的一次rollout VJP，最后梯度相加、统一clip及一次Adam；这仍是两次VJP，当前未选择或验证该实现。零更新smoke最终还原B0；未来一步对照与候选须在全部图消费后采用相同post-CFM buffers，避免把BN状态差异误当辅助效果。
