# C-010：缓存路由与文件系统边界已实现，CPU完整依赖导入已完成

本轮新增[进程内缓存/IO组件](../../assets/c010_owned_dependency_io_v1.py)及[完整归档依赖CPU检查](../../assets/check_c010_archived_dependencies_cpu_v1.py)。没有构造归档模型/训练器/数据集实例，没有恢复权重、前向、反向、更新、采样或评分；没有重跑v1/v2真实验收。

**结果须分开表述：完整依赖导入已返回、六项边界负检查通过；原CPU探测终态仍为STOP。** 原因是尾部检查错误地要求YAPF可选缓存必须以稳定文件名保存成功。保留该原始收据，不改写成PASS，也不重跑完整导入。下述只读回读和一个独立文件生命周期检查用于区分这个探测错误与真正的依赖导入失败。

## 路由与边界实现

仅在子进程内把TMPDIR/TEMP/TMP、常见依赖缓存环境变量路由到本次独立目录，并固定进程内tempfile缓存。platformdirs.user_cache_dir函数和实际平台类的user_cache_dir属性返回受控缓存路径；YAPF的显式缓存因此不再指向用户目录。没有修改系统/用户持久环境、已有缓存、.venv或归档源代码。

补齐标准Python审计事件中的open写入、mkdir、rename/replace的源和目标、remove/unlink、rmdir，以及truncate/utime的路径检查；不允许未知dir_fd路径解释，权限修改或创建链接直接拒绝。符号解析后的目标必须位于受控根内。该组件是Python审计边界，**不是OS沙箱，也不保证拦截直接native syscall或任意继承文件描述符操作**。

CPU入口复用真实后端原样的_install_archive：提取并按原hash检查53份Python源文件，再实际导入原模型、训练器、数据集、训练安全工具，并编译原状态摘要函数。未调用其构造器或恢复阶段。通过Python调用profile禁止归档类构造与计算路径，拦截torch.load；CUDA_VISIBLE_DEVICES为空，并在导入前后检查CUDA未初始化。

## 本轮实际观察

六项负检查均在专用、父进程拥有的外部fixture上执行，没有对真实用户文件进行破坏性试验：目录外open写入、mkdir、rename目标外移、rename源外取、unlink、rmdir均在系统操作前拒绝；外部保留fixture未改变。受控目录内的文件创建、重命名、删除和目录删除实际成功。

真实归档依赖导入越过mmcv/YAPF并完整返回。失败栈位于检查代码第101行的cache.is_file断言；该断言之前，_install_archive返回、Model/Trainer/Dataset属性为类的检查、CUDA未初始化、所有构造/计算/load计数为0、无研究载荷打开、依赖导入没有产生额外拒绝事件的检查均已完成。这是基于绑定源代码执行顺序与实际失败栈的回读证据，不补造未保存的类对象日志。

[原worker收据](../../logs/c010_owned_dependency_import_CPU_20261102/worker/result_v1.json)保持STOP_CPU_IMPORT_NO_AUTOMATIC_RETRY；[原owner收据](../../logs/c010_owned_dependency_import_CPU_20261102/owner_result_v1.json)约34.829秒，采样进程树主存峰642998272字节（约613.2 MiB），低于本CPU检查50秒/2 GiB限额。所属26120、29456、22416进程均已退出。没有第二次完整导入尝试。

YAPF缓存路由被实际调用3次，两份Grammar/PatternGrammar临时pickle确实写入受控cache/platformdirs目录；对应rename和remove事件也均在受控根内。不存在新目录外拒绝，除预设六项负检查外没有额外拒绝事件；研究载荷打开列表为空。

## 尾部断言为什么不合适

本机YAPF的grammar.dump在NamedTemporaryFile句柄仍打开的with块内尝试os.rename；load_grammar捕获OSError后允许使用已经生成的内存grammar，缓存不是导入成功的必要条件。此次稳定文件名不存在，但随机名临时pickle保留。

新增的[独立受控文件生命周期观察](../../logs/c010_owned_dependency_import_CPU_20261102/cache_lifecycle_probe/result_v1.json)不导入模型或重复依赖链：在本次专用目录内，打开的NamedTemporaryFile重命名实际得到WinError32，关闭句柄后同一重命名成功。结合实际YAPF源码及事件顺序，可以将此次缓存发布失败解释为Windows打开文件句柄的限制。没有为此修改YAPF或放宽路径边界。

因此撤回“必须存在稳定缓存文件才算依赖导入完成”的探测假设；**不修改任何模型质量门、损失容差、数值限额或原STOP记录**。[新增回读](../../logs/c010_owned_dependency_import_CPU_20261102/import_readback_v1.json)只认证完整导入已返回及受控路由/边界的观察，不认证真实模型恢复、RNG往返、损失接线或checkpoint恢复重放。

## 下一范围

缓存初始化问题已经在CPU层收束，无需继续用真实模型尝试逐项探依赖。下一非训练项可把这个已核对的bootstrap连接到独立v3零更新入口，静态核对原one_arm、输入与全部180/150秒、8 GiB、4/5 GiB限额不变，再执行一次原固定的两臂各单窗前向验收。不得重跑v1/v2或本CPU完整导入，不构造训练循环，不启用真实训练run、反向/VJP、更新、采样或评分；失败保留新STOP且不自动重试。

原v1/v2失败、冻结资料、旧入口、真实后端和禁用训练规格hash保持；无后台队列，尚无关于FM抖动根因或模型质量的新证据。[本轮交接](../../logs/c010_owned_dependency_import_CPU_20261102/final_handoff_v1.json)。
