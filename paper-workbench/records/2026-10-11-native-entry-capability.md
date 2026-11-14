# 原生 CPU 交接实测与句柄关闭复核失败

日期：2026-10-11。记录 R-2026-10-11-032，实验 E-190，决策 D-143。

E190唯一一次原生CPU尝试总体为`FAIL_CPU_NATIVE_ENTRY_HANDOVER`。父/子已经各自消费一次原Job、原Popen/native出生、QPC、源码与运行时关联的本地不透明CPU凭据；双向确认后，worker正常退出0、查询句柄checked close、原Job checked close且成员0。最后原Popen关闭复核使用`_closed`，当前CPython3.9的Handle定义为`closed`，因此复核拒绝，没有原Popen关闭成功收据。原FAIL及所有现场文件保留，没有原生重试或事后补PASS。

本轮与论文的关系是实测25/50步纯模型质量/成本对照执行器的进程归属、单次入口和退出链。E189已经核对真实条件bank；这次交接推进了执行可信性，但最终关闭证明缺口仍未通过，不能据此开展完整GPU参考任务。没有新动作、GPU模型计时或梯度结果，不能支持质量改善、加速或梯度等价。

| 核验 | 实际结果 |
|---|---|
| 原冻结CPU控制 | 137/137 PASS：custody43、supervisor35、worker25、support34；0失败/错误/跳过，真实API构造/进程启动被阻断 |
| 原准备源与入口 | 111份准备源、严格16入口绑定、8运行时原磁盘文件；不声称完整stdlib/OS DLL/GPU闭包 |
| 唯一真实CPU交接 | 父/子双消费、原上下文/QPC/native出生/Job归属一致；worker returncode0 |
| 原生计时 | 首QPC至正常完成4.5709039秒；随后至cleanup采样0.0003448秒；至outer采样4.6264558秒，未续原900秒owner |
| 已核实资源事实 | worker查询句柄与原Job checked CloseHandle；原Job成员0，最高worker RSS 24,526,848B |
| 整体失败 | 原Popen最后关闭判据误用`_closed`；原close成功回执null，outer关闭字段false；不能补报INVALID_HANDLE结果或完整清理PASS |
| 新修复组件 | standalone popen_close_v1采用正确`closed`与逐阶段native结果记录；37/37新CPU检查PASS；未接旧producer、未实际native运行 |
| 历史保留 | 5677路径/292,986,848B旧SHA保持，另原尝试42件文件及111源冻结复核；论文正文88504B原SHA未变 |

原Job为具体原对象，父进程只向原暂停Popen复制非继承QUERY(4)句柄，再挂入Job恢复；worker独立IsProcessInJob/QueryInformationJobObject/原PID与GetProcessTimes核验。JSON envelope/receipt只能携带候选上下文，不能构造本地live token；消费先花掉一次性凭据，再复核原source inode/SHA、runtime8文件和原QPC域。CPU权利不授予GPU/model/reference权限。

当前安装的CPython3.9 subprocess源码解释了`closed`/`_closed`不匹配。旧函数已到Handle.Close之后的判据，但原现场没有保存最后query的逐项返回值；不能用源码推断补出原Popen关闭native成功证据。新修复组件先验证原真实Popen/Handle/PID/出生/退出状态，记录每一步native返回与last-error，再核对正确闭合字段；CPU阳性只检验元数据结构，不当作live关闭或执行权威。旧v1、原失败回执、未执行的PASS专用publisher/finalizer都原样保留。

prelaunch源码bootstrap与root事后历史/文档复核在producer owner计时之外；父首QPC在受管source/runtime读取前，子启动、交接、完成、清理尝试与capture/outer发布共享原900秒，不renew，交接另有固定30秒。资源caps仍900秒/10000calls/2GiB CUDA allocated/8GiB树RSS观察/32MiB新导出含256KiB父seal预留。本轮GPU/field/model调用0，8GiB只是观测停止条件。关闭证据只覆盖追踪的query duplicate/原Job，原Popen attestation未确认；冻结helper还有未检查返回值的临时snapshot/thread/member-observer CloseHandle。native_sample_count仅为supervisor guard自己的324次采样，不是全部原生调用数。

材料仅为E189固定profile SHA标签，本轮未复读checkpoint或解码bank/模型；real GPU/reference issuer继续拒绝，未续E184的300秒现场freshness、未重试E186/E187或本轮。真实GPU/模型/完整reference/timing/新梯度和optimizer更新均0。质量`NOT_EVALUATED`、formal margin `NOT_SET`、旧VJP科学`FAIL`及完整梯度`0/2`保持，训练`NO_GO`且未授权；默认推理与sealed holdout未动。

下一项先独立接入新的关闭复核组件与阶段证据，在新的producer协议中验证最终关闭边界；此后还需actual Monitor/backend、fresh现场GPU六proof/finalseal和独立真实50 reference issuer，再准备有界完整参考任务。本轮不为修复再启动原生/GPU尝试。

证据：[原协议](../../logs/e190_native_entry_capability_20261011/protocol_v1.json)、[137项CPU控制](../../logs/e190_native_entry_capability_20261011/cpu_controls_receipt_v1.json)、[原失败](../../logs/e190_native_entry_capability_20261011/native_entry_failure_v1.json)、[原capture](../../logs/e190_native_entry_capability_20261011/cpu_native_entry_v1/native_capture.json)、[原outer](../../logs/e190_native_entry_capability_20261011/cpu_native_entry_v1/native_outer_seal.json)、[失败归档](../../logs/e190_native_entry_capability_20261011/native_failure_archive_v1.json)、[新关闭控](../../logs/e190_native_entry_capability_20261011/handle_close_cpu_receipt_v1.json)、[独立复核](../../logs/e190_native_entry_capability_20261011/source_independent_review_v1.json)。上一轮：[E189真实输入](2026-10-11-full-job-entry-material.md)。
