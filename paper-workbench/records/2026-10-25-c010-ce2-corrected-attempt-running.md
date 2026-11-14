# C-010：修复版单次C/E对照已进入真实运行

> **已结束，当前以[完整结果与判别边界](2026-10-25-c010-ce2-completed-inconclusive-result.md)为准。** 两组各8步、153824场调用完成，终态严格读回通过、资源回收；两组均REGRESSION_STOP，C原目标优化操作检查仅1/4通过。下文保留启动与中途运行快照，不表示任务现在仍运行。

2026-10-25。本条为启动状态记录，**不代表实验完成、质量通过或训练根因已确认**。

用户在收到[上次启动STOP与修复结果](2026-10-25-c010-ce2-single-attempt-startup-stop.md)后再次要求“继续推进”。本次只执行修复版的一次C/E对照，沿用各8步、153824场调用和4小时上限；不自动重试、不延长、不读取封存输出、不改默认推理。此前失败目录及其已使用授权保持；本次使用独立目录、独立启用协议和绑定新消息的单次授权，没有复用旧授权。

## 已发生的工作

- 原33项来源绑定核对通过。使用`owner_v3`、`runtime_v2`与磁盘路径转换后的`ProductionPorts`，未修改科学规则、数据来源、优化器或评分门。
- 真实owner、watchdog和worker已启动，当前已越过磁盘空间检查、输入加载及模型加载；真实神经场调用已经发生。
- [启动实况读回](../../logs/c010_ce2_fixed_single_attempt_20261024T212119Z/startup_live_readback_v1.json)在owner约106.94秒记录到第2320次场调用，处于task2的共享零步端点监测；没有完成的更新读数。owner与worker的精确身份均存活，worker在对应Windows Job内，错误日志为0字节。
- 该读回仅是这个时间点的观察；不能将仍在运行的任务计为完成，也不据此新增任何抖动、幅度、姿态或质量结论。

## 本次运行的固定范围

共享初始小头与E9父模型，C保留原完整九项监督，E使用完整自身历史端点ES；各8步，仅第8步用于质量筛查，第4步仅诊断。32个开发捕获按原8个已开放来源×2种子×2配方执行，不是独立确认。固定原目标监测、完整动作捕获及CPU评分按原阶段链衔接，不能用loss下降替代联合质量。

上限为153824次场调用、16次总更新；owner14400秒、worker及评分合计13800秒、watchdog14100秒，各阶段另有原限额。原GPU allocated/reserved 6/8GiB、worker树RSS8GiB、输出4GiB和日志64MiB的停止规则不变。这些是停止上限，不是完成时长承诺。

运行使用[本次启用协议](../../logs/c010_ce2_fixed_single_attempt_20261024T212119Z/enabled_protocol_v1.json)与[本次启动上下文](../../logs/c010_ce2_fixed_single_attempt_20261024T212119Z/user_start_authorization_v1.json)；全局旧候选与上次修复版禁用协议保持不变。单次授权已经占用，不创建任何下一次运行队列。

## 后续结果读取入口

[实际运行目录](../../logs/c010_ce2_fixed_single_attempt_20261024T212119Z/actual_run)中的`field_events_v1.jsonl`记录场调用与任务完成事件；各`task_*_readout_v1.json`保存监测和更新读数。worker终止后写出`production_worker_v1.json`；owner回收后写出`production_lifecycle_v1.json`。只有完整捕获、CPU评分、交接和既定评价通过运行完整性检查后，才会发布`production_completion_v1.json`与`production_decision_v1.json`。不能从本启动记录预言这些终态文件已存在。

本次若发生失败或超限，保留实际完成的调用/更新及失败，不自动重新开始；旧真实质量`REGRESSION_STOP`继续保留。原“不追加训练”的历史收束为启动前状态，本次授权仅覆盖上述单次对照。

## 自动退出后读回已接入

本次运行继续期间增加独立[终态读取器](../../assets/finish_c010_ce2_attempt_v1.py)，没有改动正在执行的协议或任何已绑定训练源码。该读取器只等待同一owner的精确身份退出，等待截止不超过原owner截止加30秒；不会启动训练、重试、延长或终止其他进程。

owner退出后，它核对这一次的协议/nonce、实际调用与更新计数、生命周期和已回收子进程。若完整结果存在，调用既有严格消费者核对真实终态和评分；若没有完整比较，保留worker失败及实际计数，不把0调用或部分完成升级为质量结论。读取器会在同一尝试目录的`automatic_readback_v1/`保存`final_readback_v1.json`与`result_summary_v1.md`；此处描述输出约定，不宣称结果已生成。

[读取器启动收据](../../logs/c010_ce2_fixed_single_attempt_20261024T212119Z/post_exit_reader_started_v1.json)绑定读取器精确进程身份、源码及原owner。使用上一条真实启动失败收据做了一次[定向失败分支读回](../../logs/c010_ce2_real_single_attempt_20261024T211943Z/startup_fix_v1/finalizer_failure_check_v2/final_readback_v1.json)：正确保留0场调用、0更新和“没有完整比较”，没有模型调用、训练或新质量评分。这是新增读取器的失败路径验证，不是重跑旧研究，也不代表当前实际完成分支已验收。等待收据加入前的首次定向检查及当时源码也单独保留。

## 进度：C组前4次实际更新已完成

[第一个更新里程碑读回](../../logs/c010_ce2_fixed_single_attempt_20261024T212119Z/first_C_four_update_readback_v1.json)在owner约588.05秒时记录累计13542次场调用：四个片段的共享基线已经结束，C组第1–4次原目标更新已完成，各次更新读数及第4步头快照均已保存并绑定。E组更新仍为0。当前处于task15、C组第4步端点监测，属于预先规定的中途诊断。

此时owner、worker和自动退出后读取器均存活，worker错误日志为0字节；没有另起训练、重试或扩展预算。这次元数据读回本身没有增加模型调用或参数更新。第4步不是质量终点，不选取其快照替代第8步；两组比较、原目标优化检查及生成联合质量仍未完成。
