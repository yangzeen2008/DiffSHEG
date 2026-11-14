# 导入异常、commit峰值与原进程退出复核

日期：2026-10-12；实验：E-206；决策：D-159；记录：R-2026-10-12-048。

本轮针对E205的三个缺口实现并实测新CPU版本：导入异常没有栈，失败终态依赖日志全量读取及较大回执分配，原PI退出确认只使用单次零超时等待。唯一新导入4.2104402秒仍MemoryError/整体FAIL，但正常失败done、有界栈、commit峰值和完整原生退出已保存。本次没有强制终止。E205原整体FAIL、MemoryError、worker_done缺失与PI signaled失败归档保持；本轮不修改其四份源码或旧运行时。

## 新实现与明确范围

[Windows观察器v2](../../assets/development_sampling_windows_debug_import_v2.py)保留原DEBUG_PROCESS事件、出生/映像/Job、raw commandline、Continue和owned Close账。新commit接口使用公开QueryInformationJobObject class9的144字节EXTENDED结构，保存原kernel flags/1GiB JobMemoryLimit、PeakJobMemoryUsed和PeakProcessMemoryUsed。当前commit没有该结构字段，明确为None/UNOBSERVED_BY_CLASS9；不引入内部class28，不把RSS当commit，不单凭峰值认定MemoryError唯一原因。首次、每16轮RSS和原debug退出后由driver显式调用，清理在原Job关闭前保存末次查询；第一次查询失败保原partial，不重复query补值。

当前已获取debug事件先Continue，在原共享2秒horizon内继续drain及确认原PI终态，每次等待最多20ms、最多128条保存观察；失败路径不保证全部drain完成。原PID/出生和退出状态、原API参数/返回/last_error在断言前保存；WAIT_TIMEOUT可在剩余期限内继续，WAIT_FAILED保持失败。失败的partial也进入原清理facts，不能只留下require消息。完整EXIT/Continue先于Job成员退场时先等原进程终态，不立即用强制终止覆盖该现场。RSS改以保存的历史CREATE及PID加出生关联，当前live集合删除不再误写成从未观察CREATE。

[导入worker v2](../../assets/development_sampling_torch_import_cpu_worker_v2.py)仍原base Python3.9.13、isolated/no-site/B/utf8、唯一默认importlib导入Torch和公开Popen意图audit。保留冷启动策略，只读cache状态、不主动预热或修改私有cache；成功关联门要求原COLD。Popen audit不读取或导出env，worker检查CUDA_VISIBLE_DEVICES空值。增加预开exclusive失败journal和导入前4MiB应急bytearray；应急内存属于原1GiB Job预算，caught导入/设置失败的第一步先赋None释放引用。预编码的小型FAIL只保已直接观察的异常类型，无法构造详情时标UNOBSERVED；这是best effort，不保证任意OOM均可落盘或证明allocator实际回收字节。

异常元数据最多8帧（遍历上限64），只保存filename/function/lineno，不读取locals、源码行、linecache或环境。11个固定阶段尝试保存BEFORE/RETURNED，只有实际返回且记录成功才有RETURNED；首因/次因有界且尽力保存，次因最多4项、journal失败详情预算2KiB，写入或分配失败可能丢失详情。最终journal关闭没有阶段对。事件日志改为成功write/flush/fsync后增量SHA，close只复核原fd/path身份，不再全量读回日志。parent仍独立流式hash保存原件；增量digest不替代这一核对。两记录器构造时如果fstat与close均失败，首个fstat对象保持，关闭次因尽力附到原异常；附加失败仍保首因，次因可能未知。

原worker总导出256KiB不变，分为事件224KiB、失败journal16KiB、terminal16KiB；partial writes预扣预算，不续限额。done仍只尝试一次xb创建、一次写入，不覆盖、替换或因写失败重试同路径。主回执构造失败可选择small FAIL，不能fallback PASS。done写完后的journal关闭如果失败，也不能改已写文件，须由worker非零退出和parent证据保留；saved PASS文字不能覆盖native退出不符。

[driver v2](../../assets/probe_development_sampling_torch_import_cpu_v2.py)区分导入结果和原生生命周期关联：失败worker的原root退出2可与完整physcleanup关联，但整体actual仍FAIL。成功必须同时具备原nonce/PID、source schema、冷导入returned、完整audit raw、所有子进程退出0及原PI signaled/原句柄关闭。事件及失败journal每行关联schema/nonce/PID，主回执nested及small FAIL的flat日志绑定分别与原raw/五字段核对，三件worker文件合计不超过原256KiB。

控制汇总脚本误判之后，另建[driver v3](../../assets/probe_development_sampling_torch_import_cpu_v3.py)及新目录，只增加原控制离线关联、原失败保护和新协议入口。worker_saved和terminal关联函数保持v2相同原字节；run仅改控制门的说明文字，执行逻辑保持。v2及测试源码均进入新五件source清单，没有改已消费版本或再执行控制。

预算仍60秒协作式parentdeadline、共享2秒清理、Job commit1GiB及顺序采样parent加目标树RSS1GiB、最多16进程/10,000事件（正常9,000）、总导出8MiB。单次同步native操作不被异步打断，RSS不是原子快照或硬上限。NT60仍内部兼容性边界；debug暂停、audit和fsync会改变调度，空CUDA mask不能证明第三方框架导入没有GPU API活动。

## 检查与唯一入口

[七项控制](../../tests/regression/development_sampling_torch_import_cpu_v2_checks.py)覆盖native-free初始导入/describe及布局、同horizon的timeout→signal、WAIT_FAILED原返回保存、class9峰值与未知current分离、模拟导入MemoryError后的done/有界栈、回执编码OOM仍保原导入first及两构造器close次因、失败worker与物理清理不能变成导入PASS。模拟Torch导入使用明确MemoryError stub，未执行真实Torch或Win32目标；控制只能验证这些失效路径。

七方法唯一实际执行全部ok，unittest保存`Ran 7 tests in 0.077s`及末行OK，原子进程returncode0。但root汇总正则没有消除Windows CRLF，错误地计passed=0并保存control_receipt FAIL，外部wrapper随后的assert也失败。原[失败控制回执](../../logs/e206_torch_import_cpu_20261012/control_receipt_v1.json)、stdout/stderr、消费标记及四件源码/protocol保持；不把原FAIL覆盖为PASS，不重复七方法。独立只读raw核验确认七个源码testheader逐条ok。

v3显式`--verify-controls`只读原源捕获及原stdout/stderr/marker/protocol，按splitlines逐条验证七个精确testheader、Ran7/OK和原CRLF，保存新的[有效控制证明](../../logs/e206_torch_import_cpu_v2_20261012/control_receipt_v1.json)。该新证明表示原七方法有效，不是第二次执行七方法；原汇总FAIL继续保留。独立非作者的源同行13项通过后，唯一native入口已消费，不重跑目标。

## 唯一现场与失败证据

[actual原件](../../logs/e206_torch_import_cpu_v2_20261012/actual_outcome_v1.json)为343,850字节，SHA256 `9626890d2d019d1ff4e4248fda2cd361a939582dc4aae3533e233a4d44e5ee9e`。整体`FAIL_CPU_TORCH_IMPORT_DIAGNOSTIC`，parent阶段elapsed 4.2104402秒；唯一错误是worker原MemoryError，无已保存次因。默认Torch import只尝试一次、未返回，原COLD变WARM，未保存Torch版本成功证据。工具外层进程报告exit1，driver源码失败分支声明exit2；不据外层映射推翻下面原native worker exit2。

八个栈帧明确标截断，保存SymPy `core/random.py:25`、`utilities/__init__.py:4`和importlib，末帧`_compile_bytecode:647`。只定位本次导入异常上下文；未保存具体bytecode参数或pyc身份，不能证明精确模块文件、E205/E204同一原因或唯一内存根因。

| worker原件 | 字节 / 条数 | 保存事实 |
|---|---:|---|
| [事件日志](../../logs/e206_torch_import_cpu_v2_20261012/torch_import_events_v1.ndjson) | 4,881 / 5 | READY、IMPORT_BEFORE、一次Popen意图、IMPORT_FAILED、WORKER_TERMINAL；增量SHA与parent独立raw及五字段身份相等 |
| [失败journal](../../logs/e206_torch_import_cpu_v2_20261012/worker_failure_journal_v1.ndjson) | 7,611 / 20 | 19 STAGE加1原primary FAILURE；10个实际阶段名，9个完整BEFORE/RETURNED对，IMPORT_CALL仅BEFORE，没有IMPORT_METADATA |
| [失败done](../../logs/e206_torch_import_cpu_v2_20261012/worker_done_v1.json) | 4,996 / 1 | 正常主回执失败路径，minimal=False；first与journal、事件及parent完全相等，secondary为空，编码与出版RETURNED |

三件worker导出共17,488字节，低于原256KiB。应急分配有RETURNED，释放有worker字段及冻结源码对应，但没有独立4MiB物理回收测量。本次不涉及small FAIL备用路径。done编码时journal仅17次/6,639字节，binding/identity None、final close UNOBSERVED；随后原raw多3条/972字节属于编码及出版顺序。parent最终hash20条文件不等于worker最终journal增量digest或显式close返回已保存；native exit2不能单独排除done后journal关闭异常路径。事件日志自身close RETURNED、SHA/身份已关联。

本轮三组实际出生与退出全部配对：

| 角色 / PID | 原生出生（100ns） | parent / exit |
|---|---:|---|
| Python / 7788 | 134362150317670999 | parent13988 / exit2 |
| cmd版本查询 / 31816 | 134362150337043005 | parent7788 / exit0 |
| conhost / 26704 | 134362150337187471 | parent31816 / exit0 |

209个原debug事件均在最终receipt保存Continue一次/返回成功；[ndjson原件](../../logs/e206_torch_import_cpu_v2_20261012/debug_events_v1.ndjson)是pre-Continue快照，故仍0/False。逐序关联仅有Continue三字段及3个EXIT后所属query关闭字段差异，不能把两种生命周期阶段要求为整条相等。root首次离线关联脚本因这个错误要求而FAIL，原脚本及[失败回执](../../logs/e206_torch_import_cpu_v2_20261012/root_saved_facts_audit_failure_v1.json)保留；新的离线脚本按精确差异集合通过，没有再执行任何目标。

本次termination=None，未调用TerminateJobObject。原PI同PID/出生/exit2，剩余共享horizon内一次timeout_ms20的Wait返回0、timeouts0、signaled=True；Job最终空。138个image file、3个query duplicate、2个PI和原Job保存checked物理Close；990个临时RSS句柄为close_attempts==closes_verified计数，完整逐call账只保存末两次，不能称990件完整Close账。DEBUG_PROCESS借用的OS debug句柄按EXIT/Continue契约处理，不作为本库owned手动关闭。

class9共30次成功观察（driver29加Job关闭前1），均原handle、144字节、flags0x2200和配置1,073,741,824字节。kernel历史PeakJob与PeakProcess最高均1,073,762,304字节（1024.01953125MiB），比配置高20,480字节；这就是API保存值，不推断该差额机制、真实当前commit或硬limit从未超出。PeakProcess是最高单进程、PeakJob是关联进程合计历史峰值，二者都不是current。该峰接近限额，与MemoryError共同支持commit压力候选，仍不足证明原限额唯一致错。

442完整顺序RSS采样、partial0；目标树338.777344MiB、parent20.042969MiB、采样合计358.699219MiB。RSS低于1GiB不反驳约1GiB commit峰；没有硬RSS上限证明。不同对象的perf_counter未保存epoch桥，journal预编码阶段时间UNOBSERVED，不作跨worker/parent耗时拆分；4.210秒不作无观察开销的导入或GPU采样基准。

[root保存事实复核](../../logs/e206_torch_import_cpu_v2_20261012/root_saved_facts_review_v1.json)通过只表示原件关联。独立actual同行与最终归档另存同目录，不能把事实复核PASS改写成导入成功。

工作台本轮更新后为27开放/185完成任务、267 Markdown、正文标记0、断链0；status exit0。严格check exit1，原缺致谢和27开放任务仍存在，不称整本论文检查通过。正文及受保护workbench工具保持，工具仍产生旧推荐内容，所以DASHBOARD推荐序列在生成后明确更新到D159。八件本轮文档和对应metadata纳入最终归档。

## 保护与论文关系

冻结协议及actual终态核对保护E205原18归档文件、四原源码、R047、继承E204原29项和原E206错误汇总5件，共57项；新五source、七声明core和正式正文分别核对。仅核对声明范围，不宣称重新hash全部6,909历史文件、全部第三方包、native DLL或stdlib闭包。正式正文保持原88,504字节和SHA `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`，旧VJP FAIL、完整梯度0/2、formal NOT_SET与训练NO_GO保持。

本轮完成了可解释的失败及原生退出关联，但默认Torch导入成功、模型初始化正例仍未完成。D159下一项为新canonical入口的严格角色策略：将本次观察到的Python→cmd版本查询→conhost按原birth/image/parent/所属Job关联，未知成员继续拒绝，不以固定PID或Popen意图代替native身份。先做native-free控制/独立评审，再使用原模型初始化预算240秒/4GiB/0 field取得初始化正例，随后完整50 reference和25/50同条件主线。CPU诊断1GiB不是模型初始化的4GiB预算；不修改旧已消费协议或继续重试本次诊断。

本次没有显式模型、tensor、checkpoint、科学数据或CUDA方法调用，没有optimizer更新；默认Torch导入的内部native副作用仍UNOBSERVED。不会把生命周期检查、低RSS或异常可落盘计为模型质量、GPU加速或梯度收益。

commit和等待语义按[QueryInformationJobObject](https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-queryinformationjobobject)、[EXTENDED限额结构](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information)和[WaitForSingleObject](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject)核验。返回字段保留各自范围，原API是否返回与科学结论分开。
