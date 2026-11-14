# 高频检查候选实现与CPU配对实测

日期：2026-10-12；实验：E-203；决策：D-156；记录：R-2026-10-12-045。

本轮把E202发现的瓶颈转成三个可调用候选组件，并取得一次实际CPU配对结果。22项新控制全部通过；四种计时范围各64组、共256组交替顺序配对全部匹配所声明的身份、命令和导出字节。三项组合检查平均25.429244→11.002995毫秒，累计耗时下降56.730938%。这证明候选在当前诊断进程和已归档目录中降低了检查开销，尚未证明原生模型初始化成功或GPU采样加速。

## 本轮实现

- [身份计划](../../assets/development_sampling_identity_plan_v1.py)在编译时完整复用原identity_pass_v1验证，保存不可变路径、原期望身份和SHA声明，预编译原目录首次使用顺序。每轮仍重新观察21个目录和125个文件；目录一次、文件两次，共271次lstat，保留源五字段及运行时四字段。它不跨轮保存实际stat、inode、大小或hash观察，不产生原字节核验或执行权限。私有精确类型注册表是接口边界，不是Python sandbox。
- [进程观察器](../../assets/development_sampling_process_observer_v1.py)替换原psutil.ppid整机查询，用同一held process handle的NtQueryInformationProcess读取父PID。它保留fresh Process、create_time、exe、argv、RSS、原OpenProcess(0x1000,False,pid)和唯一checked Close；原生出生/PID/活动检查从原一次加强为initial、query before、query after、observer terminal四处，因此不是严格相同的旧操作序列。检查固定ABI、NTSTATUS、ReturnLength、UniqueProcessId、ExitStatus以及同一原出生；拒绝32/64位已知process/thread/token伪句柄。borrowed handle不打开或关闭，owned handle失败保留首因和原关闭次错，不自动重试。
- [组合接口](../../assets/development_sampling_guard_fastpath_v1.py)依次调用身份计划、带原单次NT查询回执的进程观察器和E202目录候选。编译接口只保存声明；调用接口明确不检查QPC、STOP、Job、原owner/worker匹配或原权限入口，也不发行这些权限。GPU、model和默认执行链均未接入。
- [唯一驱动](../../assets/probe_development_sampling_guard_fastpath_v1.py)先冻结、独审、消费一次控制标记，再消费一次测量标记；没有自动重试。原版和候选在四个预声明范围内交替先后顺序，保存全部原始duration和对应事实。进程RSS独立观察并受512MiB上限约束，不要求相邻采样RSS相等。60秒预算为包含runtime/计划setup的协作式检查，不能打断阻塞调用，不是OS watchdog；全历史核验在该计时范围之外。

[Microsoft接口说明](https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntqueryinformationprocess)说明BasicInformation可返回父PID，并明确此内部接口可能变化。候选仅在显式调用时加载API，可缓存DLL/函数/结构定义，不缓存进程值；不支持、权限失败或结构变化都会拒绝，没有静默fallback或更强权限重开。本次只验证了当前系统、当前self PID及原0x1000显式query handle，不能保证所有Windows版本或其他进程均可用，也未审计psutil内部全部句柄/权限。

## 冻结与控制

[协议](../../logs/e203_guard_fastpath_20261012/protocol_v1.json)冻结117份源码、2,339,496字节；原110份来源五项身份和原字节保持。8份原运行时完整raw及身份保持；保护6,889件2,236,453,836字节历史、E202整个归档和R044。正式正文88,504字节及其SHA保持。[源码独审](../../logs/e203_guard_fastpath_20261012/source_peer_review_v1.json)通过后才执行。

[身份计划8项](../../tests/regression/development_sampling_identity_plan_v1_checks.py)、[进程观察器10项](../../tests/regression/development_sampling_process_observer_v1_checks.py)、[组合接口4项](../../tests/regression/development_sampling_guard_fastpath_v1_checks.py)一次共22项PASS，0失败/错误/跳过，内部0.3473604秒。控制覆盖原schema/caps/路径、不可变声明、跨轮新鲜观察及same-byte新inode拒绝、链接/reparse/类型拒绝、原文件两次身份顺序、NTSTATUS/长度/PID/活动/出生漂移、原owned/borrowed句柄关闭和首因/次错，以及组合失败后的部分事实。进程控制全部用mock，不是真实原生worker证明。未重跑E202的16项控制或其诊断。见[控制回执](../../logs/e203_guard_fastpath_20261012/control_receipt_v1.json)。

冻结前的普通代码静态检查发现进程控制草稿的多上下文with语法错误，修复后Python3.9 AST通过；源码独审又补了unsigned伪句柄拒绝及同一控制方法的坏输入值。以上发生在冻结和首次控制之前，没有覆盖已消费的控制或测量结果。

## 唯一实际CPU结果

[实际原始配对](../../logs/e203_guard_fastpath_20261012/cpu_cost_receipt_v1.json)状态PASS_CPU_FASTPATH_DIAGNOSTICS_ONLY，errors为空，内部总4.728808秒；[只由保存数据派生的摘要](../../logs/e203_guard_fastpath_20261012/cpu_cost_summary_v1.json)未重复执行任何操作。

| 范围（各64组） | 原版均值ms | 候选均值ms | 原版中位数ms | 候选中位数ms | 累计耗时下降 |
|---|---:|---:|---:|---:|---:|
| 117源+8运行时身份 | 11.523770 | 8.282336 | 11.49975 | 8.21370 | 28.128245% |
| 完整self进程观察 | 5.351503 | 0.146370 | 5.33125 | 0.14775 | 97.264875% |
| 当前归档目录统计 | 7.676911 | 2.473233 | 7.68830 | 2.45980 | 67.783490% |
| 三项组合 | 25.429244 | 11.002995 | 25.29140 | 10.95965 | 56.730938% |

累计纳秒依次为identity737,521,300→530,069,500，process342,496,200→9,367,700，export491,322,300→158,286,900，combined1,627,471,600→704,191,700。各百分比由对应累计耗时计算，不是中位数比值。组合已经包含三项操作，不能把各组件计时再次加到组合；不同预声明范围的均值也不能混用。

每组原版/候选身份回执同271次新鲜lstat及原字段，进程身份和argv完全相同，目录统计均为2,961,657字节。RSS在各次进程观察后单独检查，峰值27,897,856字节（26.60546875MiB）。身份成本比较使用本轮相同117源，不把E202的104源均值混入本轮。

候选单进程64次加组合64次，共128份实际NT回执，均为STATUS_SUCCESS、64位48字节完整结果、同一self PID、ExitStatus259及四处相同原生出生。原版与候选各128次，总256个显式原0x1000 self query handle都经checked Close；unclosed_handles和cleanup_failures为空。此关闭事实只覆盖驱动记录的显式query handle，不扩写为psutil内部所有资源、Job或GPU关闭证明。

目录候选只减少一次调用内重复祖先观察，不缓存跨轮目录或文件结果；每文件仍有原顺序三次新鲜观察，且fresh link/reparse拒绝略严。它是明确的新目录观察策略，不是原逐文件重复祖先检查的严格等价或原子快照。当前目录已经归档、缓存未控制，也没有并发出版或STOP。因此56.73%只属于本轮候选组件CPU成本，不能当作E201原现场复算、满足240秒初始化的保证或论文GPU加速比。

## 下一步接线与论文关系

实际CPU成本已降低，下一项应进入新原生初始化链，而不是继续扩展停止支线或重复本轮CPU测量。只读依赖核对发现，最小迁移需九个版本一起更新：bootstrap3→4、parent3→4、worker3→4、admission3→4、actual_model_monitor3→4、native_gpu_target3→4、inference_source_loader4→5、source_bound_model_init_backend3→4、driver3→4。admission精确匹配bootstrap类，monitor/target/loader/backend共享同一capability对象，不能只替换bootstrap、别名旧模块或monkeypatch旧registry。

新bootstrap的三个接线点是identity_checks、两次process观察和export统计。其余原QPC前后域/单调性、owner/worker完整身份与argv、Job成员/原query flags、RSS、STOP、首因失败和240秒期限均保留；完整raw来源/运行时及16材料SHA/inode注册和终态核验、每1MiB回调仍保留。原900秒/10000 calls/内存/导出上限、诊断240秒/4GiB/0 field、外层270秒和2秒清理不放宽，不续旧TTL。

源闭包须按新canonical导入重新计算：当前最低27项的保守递归AST闭包为78项，这不是本轮117冻结清单或实际执行数量。旧bootstrap导入driver又带入历史链，保留这些imports就不能假删旧路径；九路径迁移和CPU候选新依赖应按实际闭包处理，历史结果留保护清单，仍满足128源和16MiB上限。随后只在fresh协议/owner下取得一次0 forward模型初始化与owned cleanup正例，再接完整50步reference及同条件25/50步比较。

本轮原生worker/GPU/model/field/参数更新均为0，未解码数组或读取新sealed候选输出；生产接线尚未完成。E201原初始化FAIL、GPU/model/forward未知及旧VJP FAIL/完整0/2保持，质量NOT_EVALUATED、formal margin NOT_SET、训练NO_GO保持。这里的价值是降低真实实验执行器的检查开销，正式论文效率与质量结论仍需真实模型实验。

## 保存与归档

[证据目录](../../logs/e203_guard_fastpath_20261012/)保存原协议、源码同行回执、22控制、两唯一消费标记、256原始配对与派生摘要。workbench_check_v1.json保存本轮工作台检查及八文档绑定；outcome_documentation_review_v1.json离线复算保存事实并核对最终文档，final_receipt_v1.json最后做原字节关联归档。它们不提升GPU/模型、权限或科学准入。

本轮工作台完成项仅新增候选实现及CPU配对：27开放/182完成/264 Markdown、0正文标记/断链；原致谢缺失和strict退出1保持。原110源、8运行时、保护历史及正式正文原字节均保持。
