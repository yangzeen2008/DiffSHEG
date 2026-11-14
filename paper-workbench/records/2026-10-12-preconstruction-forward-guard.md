# 构造前Python拒绝器与CPU现场停止

日期：2026-10-12；实验：E-232；决策：D-186；记录：R-2026-10-12-075。

本轮实现独立的构造前Python forward拒绝器和17项真实Torch CPU控制，但唯一现场尝试在框架导入阶段被进程成员护栏拒绝，测试结果尚未产生。[实际结果](../../logs/e232_preconstruction_forward_guard_cpu_20261012/actual_outcome_v1.json)与[原生回执](../../logs/e232_preconstruction_forward_guard_cpu_20261012/runtime_actual_v1.json)保留FAILED_WINDOWS_CPU_RUNTIME_PREFLIGHT。源码审查READY、两份Python READY和驱动退出码0均不代表17项控制通过。

[guard](../../assets/development_sampling_preconstruction_forward_guard_v1.py)临时替换实际Python函数的`__code__`，使保存的function、bound/unbound alias仍进入拒绝入口；捕获第一次ForwardDenied后再次调用也受保护。替换代码保持参数形状及freevars布局，不改变defaults、kwdefaults或closure身份。普通未来子类在原父类初始化钩子执行前登记；默认拒绝Thread.start，调用方可传入compile/script等Python API。退出或安装中途失败恢复原代码、注入globals与描述符，冲突不能报告恢复成功。

[17项控制源码](../../tests/regression/development_sampling_preconstruction_forward_guard_v1_checks.py)覆盖保存别名、构造器自身及子模块调用、吞掉异常后再次调用、加载前后钩子、正常CPU初始化与内存state加载、异常恢复、线程及编译入口；另检查父类钩子的cls/kwargs、安装失败回滚，以及局部变量/freevar与拒绝器名称冲突。源码完成独立静态复核，尚无本轮执行结果。source_import只是fixture阶段标签，未执行DiffSHEG项目源码导入或真实模型构造。class body提前forward、保存C/ScriptMethod别名、CodeType重建、已有compiled callable、恶意重绑定和native threads不在保证范围；保护区外微型CPU forward设计为恢复检查，当前实际次数未知。

worker PID24984及声明descendant PID24976完成原协议、held source和base Python READY核验。随后完整Job列表发现额外PID13924映像`C:\Windows\System32\cmd.exe`、原生父PID24984，以及PID25060映像`C:\Windows\System32\conhost.exe`、原生父PID13924。实际映像、PBI、出生时间和持有句柄在判据执行前保存，未把额外成员认作允许角色。该观察发生在框架导入区间，尚无现场commandline/import-stack证据，具体来源需静态调用链与新现场复核。

原正例仅允许两个声明Python进程，因此保留失败，不事后扩展角色。guard_checks_result没有产生，Torch导入完成、17项是否进入及forward统计均未知，framework_imports保存null。主体观察0.7191846秒、118条API日志、5份进程观察，子树RSS峰值302,821,376字节（288.79296875MiB）。失败清理仅一次TerminateJobObject；四个持有进程句柄均signaled且exitCode231，完整Job变空；三个成员query句柄及原PI thread、PI process、Job共六句柄各checked关闭。同一个两秒窗口实测0.0266548秒，整体FAIL及physical_release_within_2s=false保持。应急清理事实不能替代计划正例。

四个新源码共129,635字节，另对Torch三个Python源码做raw/五字段身份观察。CPU独立协议明确20秒、树RSS1GiB、导出2MiB及64KiB保留；原owner900/diagnostic240/outer270秒、共享cleanup2秒及原source/output上限未改。同步OS调用只有观察期限，没有硬超时保证。安装的Torch为2.1.0+cu121，导入涉及框架DLL；本轮不认证完整框架/DLL/ABI闭包，不据缺少回执声称导入完成或GPU内部状态已检查。H1046历史和四源raw/五字段身份前后保持，旧E230负结果、E231有限CPU正例及R074原件保留；正式正文仍88,504字节、SHA256 35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a。

静态源码审计发现与现场父PID链一致的路径：Torch `__init__.py`的`_load_global_deps`调用`platform.system()`，经`uname → win32_ver → _syscmd_ver`使用shell探测`ver`。三次shell探测失败可走原有`getwindowsversion().platform_version`回退。该结论来自源码，尚不等于现场commandline/import-stack因果证据。下一独立revision可显式临时禁用该shell元数据探测，保持系统版本回退并精确恢复原函数；同时设置和回读Job的active process limit=2作为第二道约束，仍保留完整成员发现及未知成员拒绝。根据[Microsoft进程数限制契约](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_limit_information)，超额关联会失败并终止新进程；这一限制本身不能证明从不创建第三PID。本轮没有实施或执行该候选策略。

本轮没有真实DiffSHEG模型、checkpoint、采样、backward或optimizer更新，E229 ACTfalse；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。这项工作用于保证后续同权重、同音频条件的25/50步成本测量可控、可复核，没有新增质量、加速或梯度等价结论。下一步在独立新协议解决框架导入与进程护栏兼容性、完成17项实际控制，再将保护接到新loader/backend源码执行前；真实framework/issuer准入、原预算内零forward模型初始化、完整50步reference、25/50 GPU成本及两组梯度仍待。本轮不重跑。
