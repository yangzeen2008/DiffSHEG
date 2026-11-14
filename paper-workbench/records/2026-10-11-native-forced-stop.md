# 不响应STOP的原生工作进程强制终止复核

日期：2026-10-11；实验：E-199；决策：D-152；记录：R-2026-10-11-041。

本轮完成唯一一次真实Windows原生强制停止诊断。10项新增CPU检查一次通过；实际诊断为PASS_NATIVE_FORCED_STOP_DIAGNOSTIC，外层原QPC计时6.5314433秒。worker准备完成后故意不读取STOP；原5秒窗口到期时，父进程仍观察到同一出生的worker存活且属于原Job，随后一次checked TerminateJobObject(handle,2)终止该Job。原held Popen/native句柄核实退出码2，两个Job均清空并checked关闭，备用process.kill进入0次。

任务终态保留FORCIBLY_STOPPED_AFTER_OWNED_STOP_TIMEOUT，scientific_completion=false。诊断PASS表示预期的超时、终止和清理链通过；没有完成模型采样或科学对照。

## 本轮解决的执行断点

[E198](2026-10-11-native-owned-stop.md)已经验证worker接受所属STOP后的协作退出。本轮补它的兜底案例：worker不响应STOP时，不能仅凭stop_attempted或进程消失宣称原Job终止成功，也不能让备用Popen.kill掩盖Job停止失败。

- [新bootstrap](../../assets/development_sampling_native_forced_stop_bootstrap_v1.py)捕获原源码及固定request/ready/STOP文件，严格关联原owner、worker、出生、QPC、源和运行库。pending独占写入、fsync后以Windows同目录非覆盖rename公开，fd、pending和final按原inode及字节SHA关联。
- [新parent](../../assets/development_sampling_native_forced_stop_parent_v1.py)在原ready之后发布一次所属STOP。固定5秒期限锚定发布前原QPC tick，并受原60秒诊断和900秒owner期限约束。到期实际抛出OwnedStopTimeout，捕获同一对象保存expected_failure；意外执行/清理错误另存，不能擦除超时终态。
- 父端私有清理facade仅面向原注册NativeJob及held Popen对象。终止前保存完整8项原API观察，核实ACTIVE=259、原PID/birth、单一Job成员。原TerminateJobObject(handle,2)只调用一次，记录原参数、返回值、last_error及前后QPC；等待和Job清空共用首次清理入口起的同一2秒monotonic期限。
- [新worker](../../assets/development_sampling_native_forced_stop_worker_v1.py)完成原QUERY/成员/自身出生、命令、源和运行库检查后原子发布ready，然后执行固定stdlib sleep，故意不轮询STOP。ready记录noncooperative_behavior_declared=true、blocking_call_entry_observed=false；它不声称已独立观察到OS阻塞调用入口。
- [新驱动](../../assets/probe_development_sampling_native_forced_stop_v1.py)使用独立90秒外层watchdog Job，复验实际request/ready/STOP原字节及原context、超时、唯一终止、原退出码和两层清理。[10项新检查](../../tests/regression/development_sampling_native_forced_stop_v1_checks.py)核对保存事实的拒绝门、默认无执行、单次终止、共用清理期限和原子发布顺序。

只新增上述5份源码，没有迁移Session、Monitor或Journal版本；原E198协作停止和全部旧FAIL保持，旧控制和旧native未复跑。

## 唯一实际结果

| 项目 | 原始观察 |
|---|---|
| 新CPU检查 | 10/10 PASS，失败/错误/跳过0；内部计时0.3764492秒，唯一一次 |
| 冻结 | 36份源码695,804字节；原31份E198源原样加本轮5份；原8运行库文件4,867,917字节保持 |
| 实际启动 | 一个直接parent、一个直接worker；外层watchdog Job和内层NativeJob各一次 |
| 原QPC总时长 | 外层6.5314433秒；parent6.2052767秒 |
| 所属树RSS轮询峰 | 外层50,548,736字节（48.207MiB）；内层24,068,096字节（22.953MiB） |
| ready | 原文件61,466字节；包含原request捕获、context、QUERY/原ACTIVE进程事实、源和运行库预快照 |
| 所属STOP | 179字节，原inode562949956211061；SHA79eeb579455d53f09152961c34abf1199d26bca140d494ee855921c85d9dcb82 |
| 固定窗口 | 原发布前tick969013409101；deadline969063409101；频率10,000,000Hz，不续期 |
| 发布与响应 | 发布前至最终发布捕获后0.0090574秒；观察超时5.0280459秒；Terminate返回后样本5.0350327秒；原退出码2观察5.0386430秒 |
| 原超时 | 实际raise/catch OwnedStopTimeout/OWNED_STOP_TIMEOUT；同一原对象保存expected_failure，errors=[] |
| 原终止 | TerminateJobObject原Job handle624、exit_code2；唯一调用，原return_value1、last_error0；原worker在终止前ACTIVE且为单一成员 |
| 退出与清理 | 原held native GetExitCodeProcess=2、Popen returncode2；备用process.kill进入0次；原worker及parent Popen各8阶段物理关闭观察，两个Job空且checked关闭 |
| 清理等待 | 唯一monotonic start96906.343、deadline96908.343；等待仅用剩余期限。wait_start与wait_finish均96906.343，是原粗时钟读数，不能宣称零耗时 |
| 子进程自身终态 | worker_done、worker_query_finally、worker_query_close均UNOBSERVED；没有补造成功回执或invalid-handle6 |
| 历史与正文 | 6,740份、346,546,347字节raw SHA保持；原正文88,504字节和SHA35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a保持 |
| 科学状态 | GPU/模型调用/优化器更新0；质量NOT_EVALUATED、formal margin NOT_SET、旧VJP FAIL/完整梯度0/2、训练NO_GO保持 |

5秒是固定响应deadline，不是“worker精确在5秒被杀”的保证。父进程首次观察到期限已过时为5.028秒，随后执行原生观察与终止；5.039秒是从发布前样本到原退出观察的总时长，包含发布、轮询、调度和API观察开销。Terminate返回到退出观察约3.6103毫秒，同样不是精确OS退出时刻。单一案例没有建立最坏时延或延迟分布。

## 证据及独立复核边界

- [冻结协议](../../logs/e199_native_forced_stop_20261011/protocol_v1.json)、[源码同行复核](../../logs/e199_native_forced_stop_20261011/source_peer_review_v1.json)、[唯一控制回执](../../logs/e199_native_forced_stop_20261011/control_receipt_v1.json)
- [唯一实际终态](../../logs/e199_native_forced_stop_20261011/actual_outcome_v1.json)、[原parent回执](../../logs/e199_native_forced_stop_20261011/parent_receipt_v1.json)、[原request](../../logs/e199_native_forced_stop_20261011/request_v1.json)、[原ready](../../logs/e199_native_forced_stop_20261011/worker_ready_v1.json)、[原STOP](../../logs/e199_native_forced_stop_20261011/STOP.json)
- [首份实际离线审查FAIL](../../logs/e199_native_forced_stop_20261011/actual_independent_review_v1.json)、[只读修正审查](../../logs/e199_native_forced_stop_20261011/actual_independent_review_v2.json)：首份审查的日志正则未处理Windows CRLF，误判保存stderr中的10条通过记录，原FAIL文件保持。新审查仅以splitlines复核同一原日志并关联同一批源、文件、出生、QPC与两层关闭，绑定原FAIL；控制与现场均未重跑。

原行政helper v1也保持原字节；新[行政helper v2](../../logs/e199_native_forced_stop_20261011/seal_documentation_v2.py)只关联追加审查与原FAIL，再进行唯一工作台check及最终封存，不执行测试或原生案例。

源码同行审查者仅参与过旧Mon7/J4适配，本轮5份新源均由其独立审查；旧自有适配只核冻结字节。控制作者独立复核实际保存事实，披露自身控制实施参与，不把自己测试实现称独审。新bootstrap/parent/worker作者复核root编写的文档，实施身份披露。源码同行审查的全部历史SHA核验明确引用root的prepare实测；实际结果审查另行核对全量原字节，不混淆各自复核范围。

worker在强杀前只核实父端以QUERY权限4复制的原handle4、non-inheritable flag0、当前成员和membership；worker没有独立查询access mask。其进程被强制结束后，无法由“已退出”补出finally或显式QUERY CloseHandle成功。临时self-process观察handle在ready前由checked CloseHandle关闭，未保存单独的关闭API回执。显式Popen/Job关闭也不是系统所有句柄盘点。

2秒约束清理等待使用同一剩余期限；Windows API调用、Python观察与落盘没有OS硬实时保证，外层独立90秒watchdog负责父进程异常时的所属树收束。本轮没有新的wall/RSS超限病例。RSS只是Job所属进程树轮询读数；CUDA未观察，0为资源契约占位值。原CPU runtime的fixture_only/execution_ready标签不变，不签发GPU/model/reference权限。范围是可信固定源码的实际路径，不宣称抵抗恶意Python monkeypatch或完整框架/DLL/ABI闭包。

## 与论文主线的关系和下一步

本轮补齐“GPU实验卡住后如何终止并保留失败事实”的本地执行基础，防止未完成的任务进入采样成本和质量统计。它没有新增生成动作、25/50步GPU成本、模型质量或梯度等价证据，正文和效率/质量图不改。

资源停止支线在本轮先收束，下一项集中接通同一个actual native worker的模型初始化与关闭：fresh现场证据和原材料联合签发窄ModelInitCapability，exact-source加载E9及encoder、eval/no_grad、真实hook和owned cleanup；前向入口仍为0。当前job_admission_v3、full_backend_v3/cold loader的exact门尚拒绝，resource-only Mon7/J4不能升级为模型权限。初始化正例应来自一次新鲜实际入口，不能使用历史E184 PASS或E199 CPU事实续TTL。

随后才接完整50步reference、科学Journal、coordinator及独立issuer。窄初始化或LIMITED_COLD200_PERMISSION不能替代完整六阶段proof/final seal签发full Job权限。质量NOT_EVALUATED、旧VJP FAIL/完整梯度0/2、训练NO_GO和默认推理保持。
