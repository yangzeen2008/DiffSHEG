# 内容哈希资源检查的CPU分项成本与后迁移观察计划

日期：2026-10-12；实验：E-213；决策：D-166；记录：R-2026-10-12-055。

E213新增6项CPU控制通过，一次CPU分项计时通过；保存320项观察。最大独立分项为61源码+8运行时身份，其均值5.572ms。本轮只测当前local时钟、61源/8runtime身份、self进程和E212归档目录；完整原worker门与GPU成本未测。4个后迁移phase槽位候选已验证但未接线；E212的期限FAIL和模型/forward/CUDA终态未知保持。 [实际原始回执](../../logs/e213_hash_resource_cpu_20261012/cpu_cost_receipt_v1.json)为PASS_CPU_HASH_RESOURCE_DIAGNOSTICS_ONLY，内部总耗时1.634272秒；无新GPU/模型/原生worker启动或参数更新。E212的98.0175023秒是完整checkpoint内容哈希action区间，不能称单个回调98秒，本轮仍未取得真实tensor/node计数或模型逐回调耗时。

## 本轮计时范围与结果

[协议](../../logs/e213_hash_resource_cpu_20261012/protocol_v1.json)预声明五范围各64次、round-robin顺序；共320项计时，只有一次控制/一次测量，无重试。60秒包含runtime与plan setup，512MiB当前self RSS上限，为协作式观察，不能打断阻塞调用，未创建OS watchdog。全部历史raw复核在此计时范围外，计时使用perf_counter_ns；OS cache未控制。

| 范围 | 保存观察数 | 均值ms | 中位数ms | 累计ns |
|---|---:|---:|---:|---:|
| 3次独立原生时钟采样 | 64 | 0.468616 | 0.446700 | 29991400 |
| 61源码+8运行时身份 | 64 | 5.571506 | 5.531700 | 356576400 |
| 2次当前self进程观察 | 64 | 0.289428 | 0.273650 | 18523400 |
| 2次已归档目录统计 | 64 | 5.477303 | 5.451550 | 350547400 |
| 四分项组合proxy | 64 | 11.736119 | 11.737700 | 751111600 |

[保存数据摘要](../../logs/e213_hash_resource_cpu_20261012/cpu_cost_summary_v1.json)只由上述原始观察计算，未重复操作。最大独立分项的比较只适用于这些当前CPU样本，不是对旧98秒action的因果分摊；组合已包含四分项，不能将组合和子项再次相加，也不能将不同观测范围均值拼成实测完整native gate或GPU加速比。计时包含原组件事实构造/校验，记录的sample counter不能替代本次外层perf duration。

clock_triplet对当前独立NativeQPC对象执行3次sample，保留每次原六call receipt、当前host/boot/frequency域与非回退tick；成功全量为384测量sample，加setup1共385。原6call包含两host/boot身份、两frequency和两counter；没有缓存host/boot/frequency观察或构造原owner TTL。当前local三sample不发行原worker、Job、模型或reference权限。

身份范围编译的是E212原61源和8运行时，不是本轮65诊断冻结材料；每次21目录+2×69文件=159次新鲜lstat，成功全量128次pass。原源五字段、runtime四字段和raw_sha256_verified=false保持；计时范围本身只测metadata，全raw SHA在计时外前后检查。

process_pair每次两份fresh psutil.Process(os.getpid())与原same-held NT父PID/birth/alive/image/argv/RSS观察，代用两个self观察，绝不是当前原owner和worker身份匹配。成功全量256个原0x1000非继承owned query均唯一checked Close；[冻结E203 QueryLedger来源](../../assets/probe_development_sampling_guard_fastpath_v1.py)只复制class并将support().require换为本地require，不import或重跑其旧namespace。原observer borrowed handle不关闭；failed close不重试；finally只补从未尝试过的owned关闭。显式query关闭不证明psutil内部所有资源、Job或CUDA关闭。观测self RSS峰值28409856字节。

export_pair每次两遍E212已闭合归档目录，成功全量256遍；固定26文件/1897849字节。pre/post检查完整26命名空间与无新子目录，原SHA/五字段保持；没有原worker并发出版或STOP。归档集合比E212哈希现场文件集合不同，本次目录计时不能倒算现场耗时。两遍目录观察的成本不能写为GPU迁移/回收成本。

## 完整资源门的静态发现及未测部分

冻结[bootstrap v9](../../assets/development_sampling_native_model_init_bootstrap_v9.py)的_check依次做before sample、身份、两个进程、原Job检查、singleton_barrier、query flags、RSS、export、after sample及STOP。原singleton_barrier即使第一次query已singleton，也先调用budget；因此最短完整门至少3个NativeQPC sample、2个export、2个STOP，并额外fresh self RSS。每个clock sample中的identity前后又各做MachineGuid注册表与boot身份查询。

本轮补测3clock与2export以覆盖这些分项数量；组合顺序clock→identity→process→export与原门不同，明确只是组件proxy。STOP及原字段解析、singleton与原Job成员等待、query flags、原owner/worker出生/argv匹配、原权限入口/240秒TTL、记录/ring buffer复制以及现场并发效应没有实测。未建立完整gate因果成本模型，不删除任何新鲜观察、完整哈希或原失败否决。

CPU代码对重复组件失败保留已完成items、组合此前事实以及原process/clock异常附带receipt；计时后置失败保留操作已返回事实和原首因；无自动重试。这些由fake控制验证，不能写为本次真实故障case已经发生。

## 后迁移phase候选和观察取舍

[纯phase计划组件](../../assets/development_sampling_model_init_phase_plan_v1.py)及6项CPU控制明确保留22名称/44事件/2048字节单行cap，候选未接线，没有新v10执行actor或模型权限。E212旧22名称全部可达，没有unused名称；四个已使用观察槽framework_enable、nvml_target、model_construct、terminal_raw_recheck分别让位给model_cuda_postcheck、model_state_dict_snapshot、model_state_tensor_hash、model_terminal_state_hash。这将丢失旧四阶段的独立phase耗时，旧操作、完整gate、物理GPU目标回执及raw终核仍保留；不能称全部观测保持。

CUDA action的AFTER仍在postcheck之前；新postcheck阶段包住原action.after check，AFTER只证明该check返回，不证明异步GPU工作完全settled。首次loaded_model scope分别包state_dict操作和nested_tensor_hash操作，AFTER仍在各自action后置门之前。terminal_model scope用独立composite包第二次原state_hash调用，内部不重发首次snapshot/hash事件，避免旧duplicate phase去重把第一次事件冒充第二次；不省略、缓存或替换任一完整哈希。终核hash AFTER仍在原encoder相等断言与后续parameter/bank/owner终核之前。

候选操作/gate顺序、首因/后置否决partial和scope类型由CPU假callback验证；它没有写真实phase或测其计时。未来需要bootstrap/parent/worker/admission/monitor/target/backend/inference loader/driver九个canonical版本一同迁移并另冻结协议、控制及独审，不能只monkeypatch旧registry或复用E212权限。按本轮最大独立分项设计保全部新鲜观察和拒绝条件的CPU优化配对；再迁移九个canonical文件接通后迁移phase，取得原240秒初始化正例。

## 控制、保护和论文关系

[新增6项控制](../../tests/regression/development_sampling_hash_resource_cost_v1_checks.py)一次PASS，失败/错误/跳过0；旧E21242项只保留原件，本轮未重跑或汇总为新scope权限。冻结65件源码/参考材料，measurement仍61源；原128件/16MiB输入上限保持。[395件/21403132字节保护基线](../../logs/e213_hash_resource_cpu_20261012/preservation_baseline_v1.json)含旧357历史、E212新增源与完整26归档、不可变R054及额外E203参考源码；raw SHA和五字段保持。原runtime8按原四字段/raw SHA复核，未扩ABI认证。R049至R054与正式正文88504字节及原SHA保持，七索引以R055接续。

本轮价值是把模型执行器的剩余检查成本分解，准备达到原预算内初始化。完整50步reference、25/50同条件零更新成本和两组完整梯度复核仍待；科学质量NOT_EVALUATED、formal_margin NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、训练NO_GO。工作台原27开放任务和缺失致谢保持，不将CPU组件计时或phase计划写为论文科学结果。
