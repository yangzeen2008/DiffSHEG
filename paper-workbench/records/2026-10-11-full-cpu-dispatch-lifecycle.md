# 完整CPU调度与hook生命周期诊断

日期：2026-10-11。R-2026-10-11-035，E-193，D-146。

本轮整体 `PASS_COMPLETE_CPU_DISPATCH_DIAGNOSTICS`：54项CPU控制通过，零失败、错误或跳过；冻结完整scheduler与真实Journal实际执行3项正例及5项预期拒绝，每项一次，独立审阅通过，无自动重试。这里的实际执行是本地CPU诊断：模型body为stdlib计数回调，条件和输出为新生成的NumPy合成数组，没有Torch、DiffSHEG网络或数值RK4积分。

本轮补齐原hook合法移除、关闭后的资源检查和首发异常保留，让完整33/51窗实验方案可以实际走完。它与论文的关系是保护后续GPU纯模型25/50步比较的历史、计数、参考门和失败判定，避免清理错误遮住采样失败或把未完成窗口写成成功；当前没有新增质量、加速或梯度证据。

| CPU正例 | 独立body / hook调用 | 完成窗口 / 链 | 诊断耗时秒 | 清理 |
|---|---:|---:|---:|---|
| 两种子50参考 | 6600 / 6600 | 33 / 2 | 14.0922271 | 一次，CLOSED |
| timing `[50,25]`，seed144123 / repetition0 | 8500 / 8500 | 51 / 3 | 22.1974942 | 一次，CLOSED |
| timing `[25,50]`，seed244123 / repetition1 | 8500 / 8500 | 51 / 3 | 21.3035167 | 一次，CLOSED |

两项timing先通过3400调用的完整50参考门，再运行规定warmup与两条测量链，全部50链与该CPU合成参考逐位一致。独立审阅只解码本轮156个新合成NPZ（正例135、负控21），重建正例8链及负控参考门1链，核对正例120处全192维自身历史前缀逐位相同。参数与buffers状态hash前后不变，调用计数在状态之外，梯度及optimizer更新0。54项轻量controls与完整调度实际运行分别记载，不把stub检查当完整执行证据。

| CPU负控 | body / hook | 完成窗口 / 链 | 原始失败事实 |
|---|---:|---:|---|
| 完整50参考不匹配 | 3400 / 3400 | 17 / 1 | 参考门拒绝，25未开始；一次清理，CLOSED |
| 合成wall超限读数 | 400 / 401 | 2 / 0 | WALL_LIMIT在第401次pre-hook后、body前触发；一次清理，CLOSED |
| 合成RSS超限读数 | 400 / 401 | 2 / 0 | HOST_RSS_LIMIT在第401次pre-hook后、body前触发；一次清理，CLOSED |
| sample异常叠加close异常 | 0 / 0 | 0 / 0 | 原sample异常对象保留，原close异常为secondary；CLEANUP_FAILED，不重试清理 |
| 进入journal初始化前的失败边界 | 0 / 0 | 未知 / 未知 | backend已构造、Journal构造前注入原异常；未dispatch，原对象保留，一次清理，CLOSED |

两STOP使用合成资源读数，不是实际耗尽墙钟、制造物理RSS压力或停止原生进程组的实测；约1秒诊断耗时不能当物理停止速度。第3窗口只有开始记录，完成状态保持UNKNOWN；401次hook不等于401次body执行。journal负控不是实际目录/fsync故障，未创建Journal的窗口/链计数保持未知。整体PASS仅表示预期拒绝和原始异常证据被正确核实，不把失败任务补写成功。

coordinator保留首发异常对象，冻结scheduler拥有一次backend.close；Monitor只允许原model/hook合法清理，清理开始即禁止新forward，成功关闭后仍允许资源检查。`coordinator_postfailure_clock_reads=0`仅限coordinator自身的失败快照，不否认冻结Monitor在guarded callback失败后读取独立QPC/STOP。

先行driver_v1在namespace、controls和jobs之前预检失败：Windows解释器path `st_mode=33279`、原handle `fstat.st_mode=33206`，权限位不同使原比较拒绝。原源及[失败收据](../../logs/e193_full_cpu_dispatch_prepare_failure_20261011/failure_receipt_v1.json)冻结，原0控制/0job不补PASS；新v2仅投影 `S_IFMT` 比较文件类型，仍保留inode、size、时间与原字节hash，在新namespace验证一次。

计时为 `perf_counter_ns` 的合成身份域，非原生QPC/owner证明；RSS仅当前CPU进程观察，不含NativeJob/子进程组。本轮未新跑NativeJob或原生清理。独审确认19份冻结源码、111份已观察NumPy/psutil及解释器运行时文件前后SHA不变，不宣称完整OS/stdlib闭包；5890份保护历史共301119775B全raw SHA核验，旧R034及更早失败保持。namespace含独审与256KiB parent seal预留在审阅时共24196022B，小于32MiB，最终值以root final receipt为准。正文仍88504B，SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`，本轮未改正文或图表文件。

下一步是具体GPU完整入口与现场准入：`run_job_v1`实际入口拒绝、`full_supervisor_v2`实际入口拒绝、`full_backend_v1`仍走旧admission_v1门、`reference_files_v1`真实issuer拒绝四处仍在。需要fresh GPU六proof/finalseal、真实材料及原生parent/worker capability、独立真实完整50 reference issuer，才能做真实完整reference/timing；CPU合成参考不替代准入，不续E184旧期限。

本轮真实GPU启动、Torch/DiffSHEG模型调用、optimizer更新均0；质量NOT_EVALUATED、formal margin NOT_SET、旧VJP科学FAIL/完整梯度0/2、训练NO_GO保持，默认推理和sealed holdout未动。

证据：[协议](../../logs/e193_full_cpu_dispatch_20261011_v2/protocol_v1.json)、[54项控制](../../logs/e193_full_cpu_dispatch_20261011_v2/control_receipt_v1.json)、[源码审阅](../../logs/e193_full_cpu_dispatch_20261011_v2/source_peer_review_v1.json)、[实际终态及8份任务回执关联](../../logs/e193_full_cpu_dispatch_20261011_v2/actual_outcome_v1.json)、[独立实际审阅](../../logs/e193_full_cpu_dispatch_20261011_v2/actual_independent_review_v1.json)。上一轮实际原生停止证据见[E192原记录](2026-10-11-live-monitor-resource-stop.md)。
