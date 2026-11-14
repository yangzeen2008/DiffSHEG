# Torch导入子进程实测与失败终态

日期：2026-10-12；实验：E-205；决策：D-158；记录：R-2026-10-12-047。

本轮实现独立的Windows调试事件观察器、默认Torch导入worker及有界driver，三项新CPU控制一次通过。只执行一次本地导入诊断，4.7453592秒后整体FAIL。保存的原生事件确认本轮进程链为Python→`cmd.exe /c "ver"`→`conhost.exe`，两个子进程退出码均为0；worker记录一次导入及原`MemoryError`，没有IMPORT_AFTER，终态文件缺失。清理观察到Job最终为空、所属句柄关闭，但原PI进程signaled复核失败，完整终态没有通过。

这把“默认导入可能启动版本查询shell”的静态候选推进为E205现场事实，支持重新设计严格的所属子进程策略。E204未保存失败成员的身份，本轮也改变了启动方式和调度，不能倒推E204的具体成员或唯一根因。模型初始化正例、完整50 reference及科学比较仍未完成。

## 实现、预算与控制

四份新冻结源码为[Windows调试观察器](../../assets/development_sampling_windows_debug_import_v1.py)、[导入worker](../../assets/development_sampling_torch_import_cpu_worker_v1.py)、[诊断driver](../../assets/probe_development_sampling_torch_import_cpu_v1.py)和[三项控制](../../tests/regression/development_sampling_torch_import_cpu_v1_checks.py)，合计94,924字节。[协议](../../logs/e205_torch_import_cpu_20261012/protocol_v1.json)在控制与实际入口前冻结；[源码独审](../../logs/e205_torch_import_cpu_20261012/source_peer_review_v1.json)覆盖四份源码及保存控制原件，PASS且无阻断项。

实际入口为原Python3.9.13 base executable，`-I -S -B -X utf8`；只追加原框架目录，不执行site/.pth，不预热platform cache，不改Torch、Popen或私有cache。worker安装公开audit hook，只保存`subprocess.Popen`的可执行程序、参数和cwd意图，不读取环境字段。只调用一次`importlib.import_module('torch')`，没有显式模型、tensor、checkpoint、数据或CUDA方法调用。

parent使用DEBUG_PROCESS、CREATE_SUSPENDED、DETACHED_PROCESS和Unicode environment（flags=1037），不继承句柄，在Resume前把原根进程加入所属Job。CREATE暂停时保存PID、原生出生、映像、原始commandline、parent PID和原Job关联；commandline来自内部NT class60，仅为当前原始字符串，不能称为应用解析后的argv。每个事件的外部NDJSON在Continue前保存；Continue和物理Close的完成事实以终态native receipt为准。

固定预算为60秒协作式parent期限、共享2秒清理、最多16进程/10,000事件（正常9,000，清理预留1,000）、总导出8MiB/worker导出256KiB。kernel Job commit限额1GiB与顺序采样parent加目标树RSS限额1GiB分别记录：commit不是RSS，采样不是原子快照或硬RSS上限。单次同步native调用不能由协作式deadline异步打断。CUDA_VISIBLE_DEVICES为空只是配置事实，不证明第三方导入内部完全没有GPU API活动。

[控制回执](../../logs/e205_torch_import_cpu_20261012/control_receipt_v1.json)保存三方法各一次PASS，failures/errors/skipped均0，unittest内部0.057秒。覆盖x64 DEBUG_EVENT的176字节布局/160字节union/offset16、模块初始导入及describe不触发native、异PID终态拒绝、PID复用代际断点重置和worker无预热/无环境审计。控制没有Torch或原生target执行，不能代替现场ABI、导入成功或模型证明。

## 唯一现场结果

[实际回执](../../logs/e205_torch_import_cpu_20261012/actual_outcome_v1.json)状态为`FAIL_CPU_TORCH_IMPORT_DIAGNOSTIC`，300,110字节；[消费标记](../../logs/e205_torch_import_cpu_20261012/attempt_consumed_v1.json)先于native启动独占保存。入口一次，自动重试0，既有运行时和E204原失败保持，没有第二次导入或初始化尝试。

[210条调试事件](../../logs/e205_torch_import_cpu_20261012/debug_events_v1.ndjson)与终态receipt关联如下。原生出生均为Windows FILETIME的100ns整数；PID和数值只代表本轮原进程。

| 进程 | PID / parent PID | 原生出生 | CREATE / EXIT序号 | 原EXIT与query退出码 |
|---|---|---:|---|---:|
| 原Python worker | 36668 / 19304 | 134362133807367477 | 1 / 210 | 2 / 2 |
| cmd.exe，raw `C:\WINDOWS\system32\cmd.exe /c "ver"` | 20956 / 36668 | 134362133826736074 | 88 / 139 | 0 / 0 |
| conhost.exe，raw `\??\C:\WINDOWS\system32\conhost.exe 0x4` | 38096 / 20956 | 134362133826875779 | 92 / 145 | 0 / 0 |

三个CREATE都有完整原Job关联，三个EXIT均按PID加出生与CREATE配对；所有采样Job PID均在这三份CREATE中。210个事件都保存一次Continue尝试及成功返回。当前保存的异常事件只有三个各进程的初始断点`0x80000003`，没有保存`0xc0000409`；不能外推未观察活动不存在。

[worker五条日志](../../logs/e205_torch_import_cpu_20261012/torch_import_events_v1.ndjson)顺序为WORKER_READY、IMPORT_BEFORE、唯一POPEN_INTENT、IMPORT_FAILED、WORKER_TERMINAL。初始platform cache为COLD，失败及terminal时为WARM；Popen意图参数与原cmd raw commandline相同，native parent PID建立本轮子链。audit行本身没有子PID/映像/出生/退出权威，也没有worker QPC/domain桥，不能直接跨进程相减各自perf_counter_ns计时。

IMPORT_FAILED保存`MemoryError`，message为空，import_attempts=1且import_call_returned=false；没有IMPORT_AFTER或Torch版本返回。terminal继续保留原MemoryError，但`worker_done_v1.json`不存在。driver的首个错误是读取该缺失文件的FileNotFoundError，随后保存终态关联ValueError；这不应覆盖worker日志里的原导入失败。缺失终态的具体出版异常、完整栈和失败分配点没有保存，仍为UNOBSERVED。

现场kernel Job commit限额为1GiB，目标树RSS采样峰340.39453125MiB、parent峰19.6953125MiB、同轮parent加树最大360.08984375MiB，480轮RSS观察。没有保存Job当前/峰值commit和分配拒绝证据；低RSS不能排除commit限额，也不能证明它导致MemoryError。调试暂停、每事件记录与audit fsync会扰动调度，4.745秒不能作为未插桩导入或GPU采样效率结果。

## 清理事实与未闭合处

root EXIT210已经记录code2并完成Continue，清理开始仍观察到Job成员36668，故对原Job执行一次checked TerminateJobObject（exit2）并保存成功返回；最终成员为空。不能写“无强制调用”，也不能把所有退出描述成已证明自然退出。两个子进程的EXIT0均早于该清理调用，保持其原事实。

139份映像/DLL文件Close、3份CREATE query duplicate Close和原PI thread/process/Job共3份Close保存逐call before验证、成功Close与after invalid-handle。临时RSS query的关闭尝试及成功计数均为1,066，但完整逐call只保留末轮，不能称为独立核验了1,066份完整逐call账。原清理receipt记all_owned_handles_closed=true、Job empty=true、共享2秒horizon内完成。

原PI signaled require失败，`pi_process_exit=null`。该失败路径没有附带本地WaitForSingleObject calls，具体返回值/last_error及该PI终态出生和退出码不能从错误消息补写。原debug EXIT配对和原物理Close事实成立，完整PI signaled终态仍未通过，整体FAIL保持。

末轮RSS源字面`CREATE_EVENT_NOT_YET_OBSERVED`来自查询时live集合已在EXIT Continue后删除原worker；本轮CREATE1实际已保存。离线核验按原出生关联CREATE/EXIT，保留原raw字面并收窄解释为“当前live集合没有该条目”，不把它误写成从未观察CREATE。

## 保护、独审与论文关系

本轮前后复验四新源、七件声明核心文件、29件E204归档/R046及正式正文的原raw/五字段；prepare及独审还关联E204原93源、8runtime和原final artifact清单。七core不是完整stdlib、第三方包或native DLL/ABI闭包。本轮没有重新读取全部6,909件历史；不能沿用上轮数字宣称本轮全历史重新hash。正式正文仍88,504字节，SHA256为`35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`。

[离线事实汇总](../../logs/e205_torch_import_cpu_20261012/offline_facts_v1.json)保存本轮原raw关联、三进程配对、worker失败、清理范围和未知项；独立实际复核只读原件，不重跑任何target。同行PASS表示原证据及范围核验通过，不能把actual FAIL改为成功。

本轮价值是解决实验执行器为何可能误拒绝合法导入进程，并暴露终态记录和退出复核的缺口。它为取得可复核的模型初始化、完整50 reference和同条件25/50采样比较铺路，尚不支持论文新增质量、GPU加速或梯度结论。没有显式模型调用或optimizer更新，第三方native GPU API活动UNOBSERVED；quality NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整梯度0/2和training NO_GO保持。

## 下一项

先准备新CPU版本，不重跑E205、不修改已冻结源码：在原导入异常处保存有界traceback/阶段与Job commit观测，预留失败终态落盘空间；对原PI终态等待使用剩余共享清理horizon，失败也保留每次原返回值，避免单次timeout0替代有界退出确认。commit限额与RSS分别设计，当前低RSS不足以授权提高限额。

再以原映像、出生、parent链、Job、退出和明确角色审核默认导入子进程策略，未知成员继续拒绝，不把任意cmd/conhost名称加入通用白名单。新版本通过控制和源码复核后才安排一次新的有界诊断；随后取得原240秒/4GiB/0 field初始化与owned cleanup正例，再回到完整50 reference及25/50主线。

Windows事件和句柄语义按[WaitForDebugEvent](https://learn.microsoft.com/en-us/windows/win32/api/debugapi/nf-debugapi-waitfordebugevent)、[Debugging Events](https://learn.microsoft.com/en-us/windows/win32/debug/debugging-events)与[ContinueDebugEvent](https://learn.microsoft.com/en-us/windows/win32/api/debugapi/nf-debugapi-continuedebugevent)核对。原调试过程/线程句柄与显式owned query/PI句柄分开记录；内部NT60兼容性和第三方导入效应保留边界。
