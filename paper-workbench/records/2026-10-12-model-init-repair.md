# 模型初始化重复检查与退出等待修复

日期：2026-10-12；实验：E-209；决策：D-162；记录：R-2026-10-12-051。

本轮处理E208的两个阻断：材料相关阶段耗时223.8889518秒，Torch导入起始仅剩1.0530371秒；debug held-PI退出核验失败且局部Wait值缺失。E208整体FAIL、模型/forward/CUDA终态未知及后续物理关闭事实均保留。本轮完成源码修复和CPU语义验证，没有再次执行原生初始化，也没有产生GPU成本、质量或梯度结果。

## 保留材料检查，减少重复层

[backend v6](../../assets/development_sampling_source_bound_model_init_backend_v6.py)保持原全部checkpoint/config/九模型源读取、SHA和身份核验。仅将model_material_read中的raw读取放入monitor.action；外层前后仍执行完整模型能力与资源门，内部每个原回调使用同capability取得的原native_entry.check。

原ActualModelMonitor.check调用capability live门、_InitGuard.entry.check、Guard前后两个sample、host_rss，共5次完整native.check。新路径内部每次回调1次原完整native.check；仍逐回调检查源码/runtime身份、owner/worker出生与命令行、完整Job singleton、原QPC/240秒期限、STOP、RSS和导出上限，没有改为缓存或轻量pulse。

原第三轮至少1823个回调，对应至少9115次完整门；新内部为1823次，加native_entry获取1次及action前后10次，合计至少1834次。这是源码调用图的最低数量和CPU mock路径计数，不是实际Windows运行计时或GPU加速比。原两轮16材料完整capture/recheck保留，原1MiB分块和checkpoint mmap/weights_only加载行为不改。

[四项raw控制](../../tests/regression/development_sampling_model_init_raw_repair_v1_checks.py)运行真实抽取的monitor、admission、bootstrap与backend定义，加CPU stub，观察原单回调5次门与新内部1次；同时检查same capability/native绑定、raw读取一次、phase顺序、失败保持及原清理路径。AST归一只允许canonical引用与raw wrapper变化，其余E9构造/加载/只读逻辑相同。这些控制不创建真实Job，不读取或解码实际checkpoint，不运行模型。

## 同一清理期限下等待并保存失败调用

[事件泵v2](../../assets/development_sampling_model_init_debug_pump_v2.py)仍借用原Job、Popen、创建线程、held handle和birth。正常完成保持Wait(0)；清理先Wait(0)，只有timeout才在原QPC stop+2与调用方原monotonic期限的较小剩余额度内等待。每片最多10ms，累计最多256次，毫秒余量不足时拒绝；不新建或重置期限。

每个Wait在调用前登记，保存timeout、返回值、LastError、异常及前后两期限事实，失败也进入pump receipt。signaled后仍核对同handle/birth和退出码；晚于期限的成功不算通过，API失败与时钟失败并发时保留API首因，旧首因不被物理退出清除。成功按return 0判断，LastError保存为观测，不要求其为0。

Microsoft说明[WaitForSingleObject](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject)用返回值区分signaled、timeout和failed，failed才使用LastError取得扩展信息；[Debugging Events](https://learn.microsoft.com/en-us/windows/win32/debug/debugging-events)说明EXIT/Continue与进程内核退出完成之间需要held process等待。因此这里补等待协议；E208未保存失败值，不能据此认定其实际失败就是该竞态。

[八项等待控制](../../tests/regression/development_sampling_held_exit_wait_v2_checks.py)使用真实v2方法、纯QPC validator及内存WinAPI：timeout后signaled、非零成功LastError、正常路径无追加等待、两期限与不足1ms尾部、FAILED/异常及失败账、迟到成功、出生/handle对象变更、sticky failure/QPC回退、256次累计上限。子案例仍属于8个唯一方法，不重复旧E208控制。

## 接线、执行范围和实测控制

bootstrap/parent/worker/admission/monitor/target/backend统一v6，source loader为v7，parent引用pump v2。除backend raw wrapper、pump等待、CPU执行范围门和driver准备关联外，七份迁移组件仅更换canonical引用与命名空间；原角色账本和singleton barrier沿用冻结版本。

[协议](../../logs/e209_model_init_repair_20261012/protocol_v1.json)固定execution_scope=CPU_REPAIR_ONLY、native_execution_authorized=false。driver.run与bootstrap.load均在创建任何真实Job或原生时钟前拒绝该范围，直接parent/worker入口也不能绕过。这个协议及CPU PASS不能授权GPU初始化；本轮没有消费parent或worker尝试标记。

[唯一CPU回执](../../logs/e209_model_init_repair_20261012/control_receipt_v1.json)记录fresh12一次全部PASS，失败/错误/跳过0，耗时0.4977578秒；retained20仅关联既有原件，合计32，原历史suite FAIL继续保留。stderr的12个唯一header、Ran 12和末行OK与协议逐项关联。CPU普通子进程为60秒timeout，未创建原生Job或GPU任务，未运行Torch/模型/更新。

[源码同行](../../logs/e209_model_init_repair_20261012/source_peer_review_v1.json)在控制前完成独立静审。[保护基线](../../logs/e209_model_init_repair_20261012/preservation_baseline_v1.json)冻结118源共2733406字节，保护250件共14071290字节。包含E208的原106源、全部25artifact及final、R050和既有保护材料。E208已有SHA/身份沿用并复核；其余artifact身份为本轮捕获后保护，不补称历史已有完整身份账。正式正文88504字节及原SHA保持；七工作台索引可以按新事实更新。未重哈希全部历史库，未读取sealed输出。

## 论文主线与下一项

本轮解除的是初始化前重复检查与退出证据缺口，GPU实测改善尚未确认。下一项在新的原生协议、fresh owner和原240秒/4GiB观测RSS/0 forward预算内取初始化正例，记录材料阶段实际耗时及模型加载/清理终态；随后回到完整50步reference、25/50同条件比较和真实零更新成本/梯度复核。

quality保持NOT_EVALUATED，formal margin为NOT_SET，完整梯度科学完成0/2，训练NO_GO；执行器CPU验证不构成采样效率、模型质量或梯度等价结论。
