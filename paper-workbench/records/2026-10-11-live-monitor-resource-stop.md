# 实时Monitor资源停止与真实CPU诊断

日期：2026-10-11。R-2026-10-11-034，E-192，D-145。

本轮v3整体为`PASS_CPU_RESOURCE_STOP_DIAGNOSTICS`。wall与RSS两项真实CPU诊断各一次通过STOP、原所属进程退出及原句柄关闭核验。新CPU控制、源码审阅和独立现场审计门均通过；本轮新CPU控制共44项。

先行v1在执行前源码审核为FAIL：原suspended worker尚未assigned进入Job时，Job可以为空，原hard_stop缺失对原Popen的单独停止fallback。旧v1 CPU控制与native运行均0；原6个冻结源、协议和审阅/STOP artifacts保留，不抹除该原因。

先行v2也在执行前源码审核为FAIL，CPU控制与native运行均0；原审阅的阻断为：stop_original_process calls owner_check before each original-process wait. If that clock check raises or the original owner deadline has expired, both wait attempts can be skipped even after process.kill has terminated the original worker. kill does not set Popen.returncode. The final physical-close phase is guarded by process.returncode is not None, so it can skip the original physical handle close despite the original Popen having been created and killed.；close_original_process stores a successful physical_close observation locally, then calls join_close before returning the observation to the capture variable. If the identity join raises, the caller never receives that raw observation and remember only retains a generic join error. The successful physical native close evidence is discarded rather than preserved as a partial failed outcome.。其原6个冻结源、协议和全部已有artifacts保留。本轮使用独立v3源与namespace，增加纯fake负控检查cleanup异常、关闭关联失败及原physical observation/secondary保留边界；结论以v3原实际收据为准，不补写v1或v2 PASS。

这一步是完整执行器实际资源Monitor的CPU停止路径接入与诊断。Monitor自身读取树RSS，避免cold core的resource_reader覆盖该观察；计时沿用冻结E191 NativeJob/QPC和原900秒owner。两项诊断分别使用新鲜独立namespace及wall 2秒/RSS 64MiB子限，各一次，无自动重试。实际原始终态如下，缺失事实明确为未知：

| CPU诊断 | 原终态 | STOP原因 | owner实测秒 | 观察树RSS峰值B | worker退出码/Job剩余成员 | 关闭与原始证据 |
|---|---|---|---:|---:|---|---|
| wall | PASS_CPU_OWNED_RESOURCE_STOP | WALL_LIMIT | 2.0072851 | 33308672 | 2/0 | 原Popen八阶段/原Job checked close已核实；[原回执](../../logs/e192_live_monitor_stop_20261011_v3/actual_wall/capture_v1.json) |
| rss | PASS_CPU_OWNED_RESOURCE_STOP | HOST_RSS_LIMIT | 0.449127 | 117153792 | 2/0 | 原Popen八阶段/原Job checked close已核实；[原回执](../../logs/e192_live_monitor_stop_20261011_v3/actual_rss/capture_v1.json) |

成功的CPU STOP要求worker退出2、Job成员0，并且原Popen身份关联、冻结close_v1八阶段物理关闭及原Job checked close完整。被终止worker持有的duplicate QUERY句柄仅由OS自动回收，不称checked close；该duplicate权限4且non-inheritable，child没有该duplicate；继承helper的临时snapshot/thread/member-observer CloseHandle仍未逐项核实。本轮CPU合成field-call检查不构成模型调用、真实GPU proof、模型质量、加速或梯度证据。

完整默认caps继续为900秒/10000 field calls/2GiB CUDA allocated/8GiB树RSS观察/32MiB新导出，原deadline不renew；8GiB仅观察停止条件。诊断子限不扩完整预算，也不授予GPU或reference权限。

真实GPU完整入口仍有四个阻断：run_job_v1实际入口拒绝、full_supervisor_v2实际入口拒绝、full_backend仍走旧admission_v1门、reference_files_v1真实issuer拒绝。因此下一项仍是完整现场准入：fresh GPU六proof/finalseal、实际材料及完整50 reference issuer与完整入口接线。只修改READY不能解决这些阻断。

本轮真实GPU启动/模型调用/optimizer更新均0。质量NOT_EVALUATED、formal margin NOT_SET、旧VJP科学FAIL/完整梯度0/2、训练NO_GO保持；默认推理与sealed holdout未动。E191正常真实CPU结果、E190原FAIL和E191先行v2两ERROR均原封保留。本轮历史复核5852路径零变化；正式正文仍88504B，SHA256为`35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`，未改正文、图表或科学主张。

publisher3唯一发布尝试在首个收据读取时、任何文档写入前STOP：raw校验把open更新的访问时间视为身份变化。原失败收据保留；publisher4仅改稳定身份元组比较，排除访问时间，仍保留before/fstat前后/path-after与原字节SHA关联。本次不重跑已通过的CPU控制或两项原生诊断。见[原写入前失败](../../logs/e192_live_monitor_stop_20261011_v3/publication_attempt_failure_v1.json)。

冻结v3新源（按protocol.new_source_bindings记录）：[development_sampling_live_monitor_v1.py](../../assets/development_sampling_live_monitor_v1.py)、[probe_development_sampling_live_stop_v3.py](../../assets/probe_development_sampling_live_stop_v3.py)、[development_sampling_live_monitor_v1_checks.py](../../tests/regression/development_sampling_live_monitor_v1_checks.py)、[probe_development_sampling_live_stop_v3_checks.py](../../tests/regression/probe_development_sampling_live_stop_v3_checks.py)、[run_protocol_v3.py](../../logs/e192_live_monitor_stop_20261011_v3/run_protocol_v3.py)、[publish_workbench_v3.py](../../logs/e192_live_monitor_stop_20261011_v3/publish_workbench_v3.py)。旧v1：[协议](../../logs/e192_live_monitor_stop_20261011/protocol_v1.json)、[源清单](../../logs/e192_live_monitor_stop_20261011/source_manifest_v1.json)、[FAIL原审阅](../../logs/e192_live_monitor_stop_20261011/source_peer_review_v1.json)。旧v2：[协议](../../logs/e192_live_monitor_stop_20261011_v2/protocol_v1.json)、[源清单](../../logs/e192_live_monitor_stop_20261011_v2/source_manifest_v1.json)、[FAIL原审阅](../../logs/e192_live_monitor_stop_20261011_v2/source_peer_review_v1.json)。

证据：[CPU控制](../../logs/e192_live_monitor_stop_20261011_v3/control_receipt_v1.json)、[原v3源码审阅](../../logs/e192_live_monitor_stop_20261011_v3/source_peer_review_v1.json)、[publisher4源码审阅](../../logs/e192_live_monitor_stop_20261011_v3/source_peer_review_v2.json)、[独立现场审计](../../logs/e192_live_monitor_stop_20261011_v3/actual_independent_review_v1.json)、[整体实际终态](../../logs/e192_live_monitor_stop_20261011_v3/actual_outcome_v1.json)。上一轮：[E191原正常退出与边界](2026-10-11-native-close-integration.md)。
