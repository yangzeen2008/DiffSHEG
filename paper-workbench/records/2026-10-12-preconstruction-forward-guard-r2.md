# 显式平台回退与构造前Python拒绝的CPU实测

日期：2026-10-12；实验：E-233；决策：D-187；记录：R-2026-10-12-076。

E233在独立新协议下解决框架导入与两进程护栏的兼容性：临时关闭Windows版本信息的shell探测，保留原`win32_ver`的系统版本回退，并设置、回读Job的活动进程上限2。唯一现场中，新8项导入策略控制与原源码17项真实Torch CPU控制分别执行一次、全部通过，均0失败/错误/跳过。[实际结果](../../logs/e233_preconstruction_forward_guard_cpu_20261012/actual_outcome_v1.json)、[控制原件](../../logs/e233_preconstruction_forward_guard_cpu_20261012/guard_checks_result_v1.json)及[原生回执](../../logs/e233_preconstruction_forward_guard_cpu_20261012/runtime_actual_v1.json)保留PASS_REAL_TORCH_CPU_FORWARD_GUARD_AND_OWNED_TREE_STOP。旧E232、R075的失败原件保持；本轮没有把旧缺失结果补记为通过。

## 实际导入与forward保护

[平台保护器](../../assets/development_sampling_platform_shell_probe_guard_v1.py)持久替换标准`platform._syscmd_ver`的实际Python函数代码，返回调用传入的三元组，不调用原shell探测函数。原代码在进入前、退出后与绑定platform源码编译出的函数代码相等，defaults、kwdefaults、closure、模块属性与注入global均按持有身份恢复。guard没有预跑shell、伪造或写入uname cache；原`win32_ver`及`uname`负责原生版本回退和自然缓存。

真实导入前观察到uname cache为空；导入窗口实际经过保护入口1次，输入默认空三元组、原probe body调用0，退出恢复完整且无冲突。实际平台返回Windows，`getwindowsversion().platform_version`为10.0.26100。8项新控制另覆盖保存function/bound alias、参数及重复调用、异常恢复、无效签名/闭包拒绝、嵌套/复用拒绝和外部修改冲突；负控制的冲突状态保持，不能把“所有测试通过”写成所有刻意制造的冲突均不存在。

真实Torch 2.1.0+cu121导入完成。17项CPU控制实测21次受控入口拒绝（18次forward路径、1次Thread.start、2次compile/script），保护区间观察到的forward body为0，18份forward guard退出/安装失败回滚回执均恢复完整且无冲突。正常CPU Linear初始化及内存state加载仍允许；保护区外8次微型CPU forward用于检查恢复，单独计数，不作为项目采样结果。Python线程启动0、线程目标执行0；保存别名、构造器自身/子模块调用、捕获拒绝后再调用、加载前后钩子、原父类钩子委托、安装失败及名称冲突均取得当前实测证据。

两端读取的`torch.cuda._initialized`均为false，所有测试Tensor为CPU，没有显式GPU查询或设备分配请求。该Python状态观察不等于全程GPU内部活动追踪；Torch导入涉及框架DLL，本轮没有完整DLL/ABI闭包、映射内存或VRAM释放认证。source_import仍只是fixture阶段标签，没有执行DiffSHEG六叶源码导入、真实模型构造或checkpoint加载。class body提前forward、C/ScriptMethod保存别名、CodeType重建、已有compiled callable、恶意重绑定及native threads仍在有限保护范围之外。

## 进程准入与停止

父进程在worker PID21328和声明descendant PID8868的两份READY及持有句柄身份核验完成、完整Job列表恰为两成员后，发布绑定原协议的导入握手；worker再开始框架导入。Job限制以flags0x2008、ActiveProcessLimit2和禁止breakaway写入，原生Query返回144字节及raw布局与flags16/active40偏移相符；测试结束后再次Query，配置保持，会计及峰值字段原始字节分别保存。

现场完整成员/RSS观察没有额外成员，5份进程观察和146条API日志保存。根据[Microsoft活动进程数限制契约](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_limit_information)，超额关联会失败并终止新进程；本次限制及轮询观察不证明系统从未短暂创建第三PID，也不补证旧E232的cmd命令行或现场调用栈。

唯一计划停止后，两原持有进程句柄均signaled、exitCode231，Job完整PID列表为空；descendant query、原PI thread、PI process、Job四句柄各checked关闭一次。一个共享两秒窗口实测0.0357715秒，physical_release_within_2s=true仅限这两个CPU进程及四个持有句柄。主体观察2.5899051秒、子树RSS峰值414,814,208字节（395.59765625MiB），同步OS调用仍没有硬超时保证。

## 论文用途与后续

6个执行源码共167,010字节，其中4个新源码、2个保留的forward guard/控制源码；Torch3份及platform1份源码观察单列，不作为完整依赖闭包。H1066/45,612,409字节与所有绑定源码raw/五字段身份前后保持。CPU独立预算20秒、树RSS1GiB、导出2MiB/64KiB保留及共享清理2秒不变；原owner900/diagnostic240/outer270秒和原source/output上限不变。正式正文仍88,504字节、SHA256 35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a。

本轮补上构造前拒绝器的可执行CPU证据及框架导入停止保障，用于后续同权重、同音频条件的25/50步成本实验；没有新增动作/表情质量、加速比或梯度等价结论。E229 ACTfalse、quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO，默认执行链不变。下一步把保护接到独立新loader/backend的源码执行前、覆盖真实构造/state加载和失败清理，再核验framework/真实issuer准入并取得原预算内零forward真实模型初始化正例；完整50步reference、25/50 GPU成本和两组梯度仍待。本轮不重复执行。
