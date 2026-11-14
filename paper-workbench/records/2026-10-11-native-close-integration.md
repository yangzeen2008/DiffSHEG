# 新执行器接入与真实句柄关闭复验

日期：2026-10-11。R-2026-10-11-033，E-191，D-144。

本轮整体为`PASS_CPU_NATIVE_ENTRY_HANDOVER`。父子各消费一次本地CPU凭据，worker正常退出0、原Job成员0；worker QUERY句柄、原Popen句柄和原Job句柄均取得本轮关闭证据。

这一步补的是纯模型25/50步质量与成本对照执行器的退出可信性。它没有产生新动作、模型计时或梯度结果，不能支持新的质量改善、加速或梯度等价结论。

本轮先行v2 CPU控制为196项/2 ERROR（两个负向夹具与禁止启动保护冲突），未消费或启动v2原生入口；原133源、24文件与FAIL日志冻结保留。新v3仅修正夹具并使用独立版本/namespace，全部复验通过后才进行本轮唯一一次原生尝试，没有修改或重跑原v2检查。

| 核验 | 本轮结果 |
|---|---|
| CPU控制 | 5组196/196通过，零错误/失败/跳过；其中37项为冻结E190关闭检查的本轮复用，其余159项属于新v3模块检查；不合并为E190新检查 |
| 源码与运行时 | 147准备源、严格17入口源（包含冻结close_v1）；8运行时原磁盘文件。显式编译绑定raw bytes，绕过pyc；不声称完整stdlib/OS DLL/GPU闭包 |
| 原Popen关联 | 已取得完整原Popen八阶段关闭及原身份关联证明；完整证明要求原Popen/Handle对象与句柄值、PID/native出生/退出码、原Job注册绑定及原worker上下文一致 |
| 分阶段关闭证据 | ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED；阶段数8。成功必须同时具有公开closed=True与GetHandleInformation返回0/错误6 |
| 退出与资源 | worker returncode=0；Job剩余成员=0；观察峰值RSS=25137152B |
| 计时范围 | 首QPC至完成/停止4.8680592秒，停止至cleanup采样0.0035849秒；prebootstrap与root事后归档/文档在owner之外 |
| 历史保护 | 5750路径/294924104B原SHA保持；正式论文正文88504B原SHA未变 |

原900秒owner从父首QPC开始，固定30秒交接与清理/发布共享原deadline，未renew。资源caps仍900秒/10000 field calls/2GiB CUDA allocated/8GiB树RSS观察/32MiB新导出，预留256KiB父seal。本轮native_sample_count=346仅表示producer自身guard采样，不是全部Win32调用数；8GiB是观察停止条件。追踪的三类句柄证据不代表旧helper临时snapshot/thread/member-observer CloseHandle均已检查。

新producer保留首次原BaseException对象，关闭异常保留分阶段观察与secondary，最终发布异常不能覆盖primary；元数据validator只检查结构、不签发live/GPU/model/reference权限。本轮仅新CPU namespace一次尝试，不重跑E190，也不把E190原FAIL、null Popen关闭证明或旧TTL补成成功。

真实GPU/模型/完整reference/timing/新梯度和optimizer更新均0；未解码bank/模型或读取checkpoint；材料只保留E189 profile SHA标签。质量NOT_EVALUATED、formal margin NOT_SET、旧VJP科学FAIL/完整梯度0/2、训练NO_GO保持；默认推理和sealed holdout未动。

下一项是将实际Monitor/backend、fresh GPU六proof/finalseal和独立真实50 reference issuer接入完整执行器，取得新现场准入后再安排有界质量/成本任务；若本轮原生失败，先针对新失败补齐证明。当前CPU通过不授予GPU或训练权限。

证据：[协议](../../logs/e191_native_close_integration_20261011/protocol_v3.json)、[CPU控制](../../logs/e191_native_close_integration_20261011/cpu_controls_receipt_v3.json)、[本轮原生终态](../../logs/e191_native_close_integration_20261011/native_entry_result_v3.json)、[独立现场审计](../../logs/e191_native_close_integration_20261011/source_independent_review_v3.json)。上一轮：[E190原失败与修复](2026-10-11-native-entry-capability.md)。
