# C-010：一次C/E启动在资源检查停止，零模型调用、零更新

2026-10-25。用户在具体C/E启动范围确认后继续要求“继续推进”，本次将其解释为对该项有界动作的同意：两组各8步、最多153824次场调用和4小时，不自动重试或延长。该上下文与用户原话保存在[单次启动记录](../../logs/c010_ce2_real_single_attempt_20261024T211943Z/user_start_authorization_v1.json)，没有把它扩展为后续训练的许可。

**实际结果：启动失败，模型调用0、参数更新0、质量未评估。** Windows Job已清空、worker和owner的精确身份均不存活，watchdog正常结束。owner耗时0.625秒；没有重试、没有后续队列。此前“无训练授权”的收束记录是这一启动之前的快照，本记录为更新状态。

## 两处启动问题与处理

1. 启动前阅读发现旧`assets/c010_ce2_owner_v1.py`的命令行路径使用`require`却没有导入。旧文件和禁用协议保持原字节，增加[owner v2](../../assets/c010_ce2_owner_v2.py)精确导入检查函数；运行函数AST与旧版一致。随后为这一单次启动创建独立启用协议与绑定授权，只有这一次owner/worker实际启动。
2. 实际worker在`ProductionPorts.startup`调用`psutil.disk_usage(root)`处遇到`TypeError: argument 1 must be str, not WindowsPath`。错误发生在加载模型、构造Adam或运行任务之前；worker记录为`WORKER_COMPONENTS_STOP`，0场调用、0更新，没有生成动作、快照或新评分。`parent_parameters_and_buffers_unchanged=false`在此是未执行父模型末尾核验的默认值，不能解释为父模型被修改。

失败后补充独立[运行ports v2](../../utils/c010_ce2_runtime_ports_v2.py)：继承原ports，仅将磁盘参数显式转为`str(root)`；原阶段主体、模型数学、阈值、预算与质量门不变。[runtime v2](../../assets/c010_ce2_runtime_v2.py)选择该ports，[owner v3](../../assets/c010_ce2_owner_v3.py)选择该runtime。失败时实际使用的所有绑定源码和收据均保留，没有原地修改或覆盖。

## 新修复的验证范围

[定向CPU回归](../../logs/c010_ce2_real_single_attempt_20261024T211943Z/startup_fix_v1/targeted_regression_v1.json)在当前Windows/psutil上复现`WindowsPath`错误，并以相同实际目录的字符串路径成功读取磁盘空间；AST比对确认startup仅增加这一个转换，新入口语法解析通过。它没有启动新的模型、进程或训练，也不等于真实GPU/学习链已通过。

修复版[独立协议](../../logs/c010_ce2_real_single_attempt_20261024T211943Z/startup_fix_v1/corrected_disabled_protocol_v1.json)三个执行标志全部为false，未创建新的启动授权。原启用协议仍为当次启动快照，其授权已有独占使用标记，不能复用；本次“不自动重试”的约束保持。

旧手臂小头八步真实`REGRESSION_STOP`不变，本次启动失败没有提供新的抖动、幅度、姿态或目标优劣证据，不可与质量STOP混为一谈。未读封存输出、未改默认推理或论文。

[最终交接与实际进程收据](../../logs/c010_ce2_real_single_attempt_20261024T211943Z/final_handoff_v1.json)。
