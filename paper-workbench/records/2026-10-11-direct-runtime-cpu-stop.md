# 直接绑定运行时的 CPU 原生停止与包装器失败保留

记录：R-2026-10-11-029；实验：E-187；决策：D-140。承接[E186原生启动身份拒绝](2026-10-11-full-native-supervisor-cpu-rehearsal.md)，改为绑定CPython基础解释器直接以`-I -S -B`启动，父监督器以DETACHED_PROCESS | CREATE_SUSPENDED创建worker、固定child使用DETACHED_PROCESS。**4组112项新CPU控制一次通过；唯一原生CPU演练完成预定2秒所属STOP和Job清理，但原外层driver的内存对象/持久JSON直接相等断言失败。** 原driver失败文件保留，不生成成功回执、不重试；已有STOP现场另由离线关联与独立审阅核实。

## 当前检查与运行时边界

| 新检查组 | 实际案例数 | 本轮执行 |
|---|---:|---|
| `development_sampling_cpu_runtime_v1_checks.py` | 24 | 一次全通过 |
| `development_sampling_full_supervisor_v2_checks.py` | 23 | 一次全通过 |
| `development_sampling_full_outcome_v2_checks.py` | 52 | 一次全通过 |
| `development_sampling_full_cpu_worker_v2_checks.py` | 13 | 一次全通过 |

[CPU控制回执](../../logs/e187_direct_runtime_cpu_stop_20261011/cpu_controls_receipt_v1.json)112项全部PASS；[原冻结协议](../../logs/e187_direct_runtime_cpu_stop_20261011/protocol_v1.json)与[源码闭包](../../logs/e187_direct_runtime_cpu_stop_20261011/source_cluster_manifest_v1.json)绑定67个来源，未重跑旧生产检查。绑定的8份在磁盘原文件为virtualenv配置、CPython `python.exe`及`python39.dll`、psutil的4份Python源与1份Windows扩展；检查原inode/mtime/大小/SHA。显式源码编译绕过已有`.pyc`，固定扩展按准确路径加载，预存psutil没有本模块私有对象归属时拒绝。**这不是完整标准库、OS DLL依赖闭包或已加载映像的密码学证明。**

完整33/51窗口、6600/8500调用结构控制仍是私有合成元数据/原始字节文件的契约验证，没有产生研究采样。真实reference issuing与actual factory继续拒绝；fixture JSON、bool或单独输出文件不能取得真实采样权威。

## 唯一原生 CPU STOP 的可核实事实

严格所属树保持owner→actual_worker→actual_child，只捕获以下2个原birth，没有放宽到console host、redirector或任意第三进程：

| 固定角色 | 原PID | 原birth | 父PID |
|---|---:|---|---:|
| actual_worker | 36584 | `1791696770.9638443` | 23000 |
| actual_child | 7816 | `1791696771.335192` | 36584 |

worker与child均为原绑定base解释器和固定worker源/角色argv；原暂停Popen身份等于实际worker身份，stdout claim、worker/child握手、资源和[原STOP文件](../../logs/e187_direct_runtime_cpu_stop_20261011/cpu_native_rehearsal_v1/stop_requested.json)关联原owner PID/birth/nonce与原QPC域。原primary为`execution:OWNED_STOP_REQUESTED` / `SupervisorError` / `OWNED_STOP_REQUESTED`，secondary为空；`completed=false`表示等待进程按预定被停止，并非完整采样完成。

原QPC频率10000000Hz，启动至STOP 20305381ticks=2.0305381秒；STOP后清理284771ticks=0.0284771秒；执行加清理2.0590152秒。Job原成员最终0、running/zombie为空、原Job CloseHandle成功，原Popen/worker退出码15，两原birth由独审确认不活跃。Popen进程退出不另证明其物理WinHandle CloseHandle；不写成全部handle已关闭。capture/outer累计原生QPC样本为1276/1278，native API总调用次数未逐项计数。树RSS观测峰值45748224B；8GiB仍是轮询观察与停止条件，没有OS硬RSS限制。这是CPU启动/等待/停止时间，不能作为模型采样成本或25步加速结果。

本fixture使用原900秒owner预算及2秒STOP触发，核验STOP和固定2秒清理期；未执行旧2秒wall前门的[2.000,2.010]秒准入检查。当前2.0305381秒不算旧wall2严格准入PASS。

## 原driver失败与离线复核须分开记录

[原driver失败回执](../../logs/e187_direct_runtime_cpu_stop_20261011/cpu_native_failure_v1.json)保留`AssertionError`及原traceback：`assert durable==capture and outer['original_runtime_unchanged'] is True`。独立源码追踪确认12处关键QPC identity值在内存中使用tuple，JSON持久化后成为list，导致该直接对象相等断言失败；原内存对象未另保存，原因确认来自冻结源码与原traceback的关联。`outer.original_runtime_unchanged=true`。失败不代表原driver PASS，未补造`cpu_native_result_v1.json`。

[单独离线关联](../../logs/e187_direct_runtime_cpu_stop_20261011/offline_reconciliation_v1.json)对已存文件复核序列化等价、STOP结构和原source/runtime/握手/空stderr日志绑定；本次离线复核native、GPU、模型调用均0。[独立源码及原始终态审阅](../../logs/e187_direct_runtime_cpu_stop_20261011/source_independent_review_v1.json)核对原文件绑定、2角色、原deadline和清理，不以离线审阅续期或替换原失败。归档状态为`COMPLETE_CPU_NATIVE_STOP_WITH_WRAPPER_SERIALIZATION_FAILURE_PRESERVED`。

另在[新包装器v2](../../logs/e187_direct_runtime_cpu_stop_20261011/run_cpu_native_rehearsal_v2.py)补JSON序列化等价比较，并以[独立的publication JSON控制回执](../../logs/e187_direct_runtime_cpu_stop_20261011/publication_json_controls_receipt_v1.json)记录5项纯CPU控制通过；这些不是主冻结协议的112项或67源闭包追加复跑。新v2默认describe无IO，显式`--cpu-native-once`使用旧已消费marker/namespace时拒绝；本轮没有实际执行v2原生演练。此次修复只补未来包装器的发布比较，不改已消费v1原件或替代它的失败。

## 与论文主题的关系及下一项

这一轮为后续纯模型的质量与成本对照补可靠运行和停止基础：同一原预算下发生失败或中断时，保留原始身份、资源、错误和输出完整性，防止把中断结果或续期任务当成完整对照。它支持实验执行可信性，尚未证明25步模型质量、自然度、效率或训练梯度改善。下一项是fresh具体real capability、source/proof/material复验与finalseal issuing、独立真实完整50 reference文件authority，才准备新的有界reference任务；新v2包装器仍未实际运行，不自动原生/GPU重试。

固定900秒原owner、10000 field calls、2GiB CUDA allocated、8GiB树RSS、32MiB累计导出含256KiB父seal保留；原CPU namespace最终编码文件83070B，其中outer seal写入前累计72611B，符合原导出预算与seal保留。300秒目标新鲜度与900秒原owner生命周期分开；不复用或续E184已消费TTL。本轮GPU/模型/field calls/CUDA与参数更新0、未解码研究数组或sealed holdout，默认推理不变。质量NOT_EVALUATED、formal margin NOT_SET、旧VJP数值FAIL/梯度完整0/2、训练NO-GO保持。

发布前复核5206个保护历史路径、270427613B、E186 record/final receipt及正式正文均保持。正文88504B，SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`；DASHBOARD与最终回执由root另行生成。
