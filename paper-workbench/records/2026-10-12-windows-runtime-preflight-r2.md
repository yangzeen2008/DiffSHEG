# 就绪绑定与Windows CPU进程树停止正例

日期：2026-10-12；实验：E-231；决策：D-185；记录：R-2026-10-12-074。

本轮修复进程角色识别和失败证据保存，在独立新协议下完成12项纯CPU控制及一次真实Windows现场正例。两个指定base Python进程完成source-bound READY与持有句柄身份核验，完整Job列表没有额外成员；计划停止后两进程退出、Job变空、四个持有句柄checked关闭，统一两秒窗口内实测0.0025713秒。[实际结果](../../logs/e231_windows_runtime_preflight_cpu_20261012/actual_outcome_v1.json)和[原生回执](../../logs/e231_windows_runtime_preflight_cpu_20261012/runtime_actual_v1.json)保存PASS_WINDOWS_CPU_SYSTEM_ABI_AND_OWNED_TREE_STOP。

## 修复与控制范围

新helper在原生API返回后、身份判据执行前保存partial输出，包括PID、PBI原字节与返回长度、出生时间、映像字符串及字符数、Job/RSS事实；失败时保留最后完整观察。父进程先验证worker READY，取得声明的descendant PID，再以原持有句柄核验其native PID/出生/父进程/映像/Job及descendant READY。未声明成员仅记录为UNCLASSIFIED，不再把任意第二成员当作指定子进程。

[12项新控制](../../logs/e231_windows_runtime_preflight_cpu_20261012/controls_receipt_v1.json)各执行一次，覆盖失配映像和父PID的partial保存、READY角色/布尔PID拒绝、就绪先于角色、未知成员、单一清理截止点、尾部超时/重置/自然退出/缺少关闭等拒绝条件。保存的verbose names、单Ran12/OK与raw stdout/stderr在Native执行前从同一已验证字节重新解析；这些是纯数据控制，没有DLL/GPU或模型调用。

[源码独审](../../logs/e231_windows_runtime_preflight_cpu_20261012/source_peer_review_v1.json)绑定helper2、driver2与checks2三源，共89,072字节。新协议明确采用DETACHED_PROCESS：primary=0x0C（挂起且不附着父控制台），descendant=0x08；不叠加CREATE_NO_WINDOW或CREATE_NEW_CONSOLE。这是独立启动策略变体，依据[Microsoft创建旗标](https://learn.microsoft.com/en-us/windows/win32/procthread/process-creation-flags)及[控制台创建契约](https://learn.microsoft.com/en-us/windows/console/creation-of-a-console)，不证明旧E230 PID28544身份或其失败根因。

## 一次现场结果

Job创建一次，原PI worker PID38540与声明descendant PID21576均为绑定的base Python3.9.13映像。两子进程验证原协议和源码raw/五字段身份后执行同一held bytes；两份READY与原持有句柄PID/出生/父PID/映像/Job重核一致。descendant角色分配有worker READY先行证据，5份进程观察及完整成员/RSS历史保存；没有额外或未解决PID。108条实际API调用日志保存，观察的子树RSS峰值30.59765625MiB。

只调用一次TerminateJobObject；两原持有进程句柄signaled且exitCode均231，完整Job PID列表为空。descendant query、原PI thread、原PI process及原Job四句柄各checked CloseHandle一次，无alias重复关闭。清理只有一个start/deadline/end，终止、等待、空Job查询及全部关闭共用两秒；physical_release_within_2s=true仅认证本次两个CPU进程及四个持有句柄，不覆盖框架DLL内存或VRAM。

观察主体0.4148326秒，截止清理后的source/runtime/system-image raw复核末尾，最终JSON发布在该点之后；同步OS调用未获得硬超时保证。独立CPU子预算20秒、树RSS128MiB及共享2秒保持，原owner900/diagnostic240/outer270秒及原source/output上限未变。磁盘kernel32/ntdll/psapi三映像与21个已解析函数地址所属路径已经观察，未验证mapped-memory内容或全部stdlib/framework依赖。

## 论文边界与后续

E230的closed11、负结果与R073原件保持，原未知映像没有补猜；H1025/43,906,657字节及三源raw/五字段身份前后保持，正式正文原88,504字节SHA不变。旧79CPU控制没有重计。本次证明新进程识别与CPU停止流程可执行、可复核，为后续同权重/同音频条件的25/50步GPU成本测量提供运行保障。

本轮没有模型初始化、forward/backward、GPU查询、checkpoint/数组材料读取或optimizer更新，也没有新增采样速度、梯度等价或动作/表情质量结论。E229 ACT仍false，quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。

下一步补构造前全区间forward拒绝覆盖及framework/真实issuer现场准入，再执行有界模型初始化。当前后置forward钩子不单独证明构造与加载全区间零forward；真实完整50步reference、25/50 GPU成本和两组梯度仍须分别测量。保存事实及八份工作台文档经独立复核后封存，本轮不重复实跑。
