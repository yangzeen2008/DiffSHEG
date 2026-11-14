# 新四来源真实前门通过与Windows资源元数据冲突

记录：R-2026-10-11-021；实验：E-179；决策：D-132。承接[E178执行器与启动身份修复](2026-10-11-development-sampling-producers-and-boot-identity.md)，本轮建立新的固定证据目录并执行一次顺序链。当时设备、生产wall/RSS停止、独立preprobe review及limited200许可均成功；唯一成本worker在输入绑定校验阶段因资源元数据替换报WinError5而失败。模型调用0，尚未读取权重或解码输入数组，没有采样耗时或新质量结果。本轮前门证明现已超过300秒有效期，仅作历史执行记录，当前GPU准入为false。

## 新版本准备和实际终态

六个v2模块及五个v2回归套件精确迁移固定namespace/import/self路径与admission摘要；E176/E175输入、E9材料预期身份、schemas、TTL和预算保持。CPU rehearsal另设独立目录，防止fixture进入真实proof namespace；停止证明发布补齐BaseException撤回。220项生产CPU控制及19项行政guard控制一次通过。外层Windows Job在暂停状态附加producer，包含其nested Job；中断、超时和输出上限走原2秒清理。每阶段还验证成功status/flags，退出码0的NOT_ADMITTED会停止链。独立初审FAIL及旧helper保留，修复后v2审查PASS并冻结16源码。

| 实际一次作业 | 含清理的所属墙钟 | 所属树RSS峰值 | 结果 |
|---|---:|---:|---|
| 本轮target | 2.500秒 | 426,332,160B | 当时RTX4070 SUPER身份查询成功，Job空 |
| 生产wall停止 | 2.016秒（执行2.000，清理0.016） | 32,448,512B | WALL_DEADLINE，Job空 |
| 生产RSS停止 | 0.282秒（执行0.266，清理0.016） | 116,273,152B | OWNED_RSS_LIMIT，Job空 |
| cold200入口 | 0.797秒（失败所属worker，非采样时间） | 54,218,752B | WORKER_NONZERO_EXIT；实际forward 0 |

独立preprobe reviewer进程与所有原owner/owned身份不同；实际LIMITED_COLD200_PERMISSION仍保持材料复验、real_backend_admitted和execution_ready为false，不能解释为完整采样许可。单链行政墙钟9.547秒，严格在第一次失败处停止；未调用complete review/verify，也无source_cost规范证明或worker_report。原dispatch证据窗口为300秒，现已过期，不复用旧前门或延长TTL；下一次必须fresh独立准入。cold上限900秒/200实际forward、allocated2GiB、所属RSS8GiB、导出32MiB、清理2秒。没有续期、扩预算或模型重试。

失败原始trace指向adapter.validate_protocol的流式输入绑定检查回调：worker尝试将worker_resources.json.pending替换为worker_resources.json，被Windows拒绝。该步骤早于np.load/ZipFile及build_real_backend，最终telemetry的field_calls/CUDA峰值均0。父级“缺成功report/有pending”异常是次错，不能覆盖原始worker原因。输入包字节可能已部分流式哈希，不宣称没有读取bank字节。

独立终态复核核对规范proof/raw/native及当前源码/日志绑定；35个owned出生身份、5个owner出生身份当前均退出或不匹配。额外只读GPU进程查询无所属PID；既有桌面进程没有被终止，也不宣称整个GPU空闲。失败回执和原目录已消费，后续不可覆盖或改写为成功。

## 独立CPU共享读取和替换协议

当前冻结owned_v2._strict_load使用普通Path.read_bytes，Windows读句柄未共享删除；原子替换可能与它冲突。[Microsoft CreateFileW文档](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew)说明FILE_SHARE_DELETE允许后续delete/rename访问。[FILE_RENAME_INFORMATION文档](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/ns-ntifs-_file_rename_information)另列普通rename对已打开目标的限制，以及POSIX replace flags允许保留已有句柄的不同语义；share7不保证普通os.replace能替换持锁目标。本轮没有接入POSIX rename。CPU对照只提供读写冲突机制证据，现场具体持锁者未知，不能排除其它scanner。

首次[共享元数据模块v1](../../assets/development_sampling_shared_metadata_v1.py)复用已冻结原生descriptor opener，尝试在同句柄检查regular/type/size和严格JSON。实际24项CPU控制中23项成功、1项ERROR：即使目标使用delete-sharing句柄，普通os.replace在持锁目标上仍返回WinError5。因此只增加reader不足以证明替换行为可靠；未执行v1真实CPU夹具，实际native作业/替换尝试0。失败源码快照、原stderr及正式FAIL回执均保留。

另建[CPU共享元数据模块v2](../../assets/development_sampling_shared_metadata_v2.py)，同一个元数据替换I/O仅对WinError5/32/33最多尝试5次、累计请求wait最多75ms，沿用原deadline/STOP，无递归telemetry。实际37项CPU控制37/37通过；独立静态审查仍FAIL：finished_monotonic的clock读取在记录原OSerror或已替换状态之前可能中断，从而丢失原I/O结果事实。v2源码/控制PASS及独审FAIL均保留，真实v2夹具未执行，不能用控制通过代替协议完成。

最终另建[CPU共享元数据模块v3](../../assets/development_sampling_shared_metadata_v3.py)，先固定原替换成功/失败事实，再读取finished clock并补齐两个中断控制；I/O异常和已替换事实必须跨中断保留。其同descriptor type/size、limit+1、严格UTF8、重复键/非有限/整数与深度限制，以及最多5次/75ms请求wait、原deadline/STOP与非递归telemetry范围保持。短锁释放后的成功与持久锁5次失败/旧canonical保留须由新夹具及原始尝试日志分别验证；最终夹具状态见下。它不会重启worker、作业或模型，也不续期。扫描只对两个明确pending名字的枚举后消失保守计入固定reserve，未知或规范文件消失继续拒绝；256项/32MiB上限保持。请求wait上限不代表操作系统调度延迟保证。

v3真实CPU夹具首次实际运行仍FAIL：短锁同一I/O实际3次尝试后替换成功，随后Popen的venv launcher与实际writer出生身份被错误要求相等，严格拒绝；persistent/race阶段未启动。这不是create_time浮点误差。原始负终态、两层launcher/writer PID/create_time关系及原Job空状态保留，[v3独立FAIL审查](../../logs/e179_development_sampling_cold200_20261011/shared_metadata_repair_review_v3.json)没有因39控制通过而放行。另建夹具v4，writer用当前worker psutil.exe()的底层解释器，补PYTHONPATH保留依赖，继续严格出生身份核验及原预算；模块v3/39控制没有改写或重跑，GPU链没有重跑。

模块v3控制状态：`PASS_SHARED_METADATA_V3_CPU_CONTROLS`；实际CPU夹具v4状态：`PASS_SHARED_READER_V4_NATIVE_CPU_FIXTURE`；独立复核v4状态：`PASS_SHARED_METADATA_MODULE_V3_AND_REAL_CPU_FIXTURE_V4`。模块v3修复39项CPU控制及新夹具v4独立通过；当前通过控制合计278。真实CPU夹具v4的12项运行观察单列，不与239+39控制混加。独立scratch与所属输出范围分别计量，原始观测/清理或未启动证据保留；CPU文件I/O次数不能解释为模型调用。当前冻结生产v2源码、source_freeze和本轮实际证明原样保留；CPU修复v3尚未接入新的生产版本，不能倒补E179成本证明，也没有第二次GPU成本尝试。

实际夹具v4所属执行1.719秒：短锁WinError5后第3次同I/O替换成功；持久锁5次WinError5后拒绝，旧canonical完整保留；race24个逻辑更新共27次尝试，281次完整单调snapshot读取。合计26个逻辑I/O、35次元数据替换尝试，加1次首次诊断标记；不是模型调用。旧scanner真实pending消失观察3次，注入控制另有覆盖。scratch峰值39310B，所属输出和scratch合计90597B；Job空，9个精确出生身份全部退出。

行政记录保留第一次迁移的LF/CRLF匹配失败、独立初审FAIL、终态review helper的预算等式/Windows stderr解码错误，以及v1 CPU控制捕获的Windows解码行政异常。v1/v2文档helper未执行草案单独保留；文档v3首次在解释器解析阶段编码SyntaxError，record及索引均未写、dashboard/check未启动，原源码与stderr保留后另用v4完成实际文档更新。不以草案中预期PASS替代实际结果。所有修正与再次CPU验证都不触发模型重试。

## 论文关系与下一步

本轮首次取得新四来源实际target/生产停止及独立冷探针前门证明，消除了旧boot身份拒绝；成本实测仍因执行故障未取得。四来源继续是train开发片段，输入/GT已使用；旧六来源25/50效率与手指动态代价的限定结论保持。正式margin为NOT_SET，strict0仅工程筛选；没有新的姿态、速度、jerk、幅度、手指、表情或diversity结论。

D-132：下一项在新生产版本接入已通过的CPU读取/替换/扫描协议，冻结新协议与新目录并重新取得独立准入，再安排同一预算的一次cold200。取得cold200成本后才准备独立封存双完整50参考；当前不自动完整50/25计时、训练、默认推理变更或sealed读取。旧VJP科学FAIL/完整0/2保持；正式论文正文原SHA保持。

证据：[239项准备控制](../../logs/e179_development_sampling_cold200_20261011/source_freeze_v1.json)、[独立源审查v2](../../logs/e179_development_sampling_cold200_20261011/namespace_independent_review_v2.json)、[唯一链终态](../../logs/e179_development_sampling_cold200_20261011/chain_terminal_v1.json)、[独立终态复核](../../logs/e179_development_sampling_cold200_20261011/actual_terminal_review_v1.json)、[v1控制FAIL](../../logs/e179_development_sampling_cold200_20261011/shared_metadata_controls_receipt_v1.json)、[v1夹具未执行](../../logs/e179_development_sampling_cold200_20261011/shared_reader_cpu_fixture_receipt_v1.json)、[v1独立FAIL](../../logs/e179_development_sampling_cold200_20261011/shared_metadata_repair_review_v1.json)、[v2控制PASS](../../logs/e179_development_sampling_cold200_20261011/shared_metadata_controls_receipt_v2.json)、[v2夹具未执行](../../logs/e179_development_sampling_cold200_20261011/shared_reader_cpu_fixture_receipt_v2.json)、[v2独审FAIL](../../logs/e179_development_sampling_cold200_20261011/shared_metadata_repair_review_v2.json)、[v3共享控制](../../logs/e179_development_sampling_cold200_20261011/shared_metadata_controls_receipt_v3.json)、[v3实际CPU夹具FAIL](../../logs/e179_development_sampling_cold200_20261011/shared_reader_cpu_fixture_receipt_v3.json)、[v4实际CPU夹具](../../logs/e179_development_sampling_cold200_20261011/shared_reader_cpu_fixture_receipt_v4.json)、[独立CPU修复复核v4](../../logs/e179_development_sampling_cold200_20261011/shared_metadata_repair_review_v4.json)。
