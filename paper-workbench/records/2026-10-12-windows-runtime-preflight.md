# 真实Windows运行时预检与失败停止回执

日期：2026-10-12；实验：E-230；决策：D-184；记录：R-2026-10-12-073。

本轮在独立命名空间执行一次真实Windows CPU预检，实际创建1个Job及原始挂起进程，再核验Job成员身份。结果为FAILED_WINDOWS_CPU_RUNTIME_PREFLIGHT：第二Job成员的映像未满足原base Python判据，完整双Python就绪正例没有完成。[原始结果](../../logs/e230_windows_runtime_preflight_cpu_20261012/actual_outcome_v1.json)及[现场回执](../../logs/e230_windows_runtime_preflight_cpu_20261012/runtime_actual_v1.json)保留，未重试或修改冻结源码。

## 准备与实际观测

[源码独审](../../logs/e230_windows_runtime_preflight_cpu_20261012/source_peer_review_v1.json)限定为独立Windows CPU系统ABI及进程树预检，审查2份新源码，共58,556字节。原E229 closed32、H960与当轮新增材料合并为H1011/43,191,485字节保护集合，运行前后raw SHA及五字段身份一致；R072和正式正文保持。E229的79项旧CPU控制没有计为本轮新控制，原Native候选目录仍不存在。

现场调用GetSystemDirectoryW，并观察kernel32、ntdll、psapi三处绝对加载路径、函数地址所在映像路径、磁盘raw SHA/身份与PE标头；自然x64布局检查通过。这里的哈希针对磁盘文件，未校验已映射内存、内部调用链或全部stdlib/framework依赖，不能报告为完整模型ABI准入。

原CreateProcessW使用CREATE_SUSPENDED和CREATE_NO_WINDOW，保留创建时的process/thread句柄；原进程PID26876经Job分配、singleton、PID/出生/父进程/映像及ResumeThread检查后继续。PID28544随后成为第二Job成员，QueryFullProcessImageNameW返回成功，映像判据拒绝。worker_ready与descendant_ready均未生成，因此不能证明两个预期Python进程均已执行验证后的源码或就绪。

冻结v1会在两份ready之前把任意nonworker成员当成descendant；失败映像字符串及该成员的完整输出缓冲区没有存入回执，无法确定它是预期Python还是辅助进程。cleanup中descendant标签指该第二成员变量，不是已验证的Python身份。当前只能确认拒绝点及这一观测缺口，不能推断具体根因。

## 同一两秒窗口内的清理事实

失败后只调用一次TerminateJobObject。原持有句柄观察到PID26876、PID28544均signaled且exitCode=231，完整Job PID列表为空；descendant query、原PI thread、原PI process、原Job四句柄均checked CloseHandle成功。所有终止、等待、空Job查询和关闭共用一个两秒绝对截止点，实际观测0.0027818秒，无第二次清理额度。

这些是本次应急停止的实际事实。完整正例未完成，现场字段physical_release_within_2s仍为false，不能改成通过或授予E229执行权限。同步系统调用没有硬超时保证；观测主体耗时0.190717秒，截止清理后的源码/runtime/system-image raw复核末尾，最终JSON发布在该观测点之后。独立子预算20秒、CPU树RSS上限128MiB；原900/240/外270秒、共享2秒及原输入/输出上限均未改动。

## 论文关系与下一步

本轮为同权重、同音频窗口与同采样条件的25/50步计算成本测量补充失败可见性与现场停止证据，没有新增采样耗时、梯度等价或动作/表情质量结果。模型forward/backward及optimizer更新0，未导入Torch、查询GPU、读取checkpoint或数组材料；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。

下一轮先在独立版本将失败API的PID、出生、父PID、映像字符串、返回长度与原生状态在判据前保存；等待source-bound ready声明后，再以持有句柄和完整Job列表核验预期descendant，未知辅助成员仍须拒绝或单独记录。完成新源码独审与有界协议后才执行新现场诊断，不重跑本轮once marker。模型初始化另需构造前全区间forward拒绝覆盖：现backend17在构造/加载后才安装钩子，计数为零不单独证明全区间零forward，也不是已发现违规。

本次采用的系统API契约参考：[AssignProcessToJobObject](https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-assignprocesstojobobject)、[TerminateJobObject](https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-terminatejobobject)、[NtQueryInformationProcess](https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntqueryinformationprocess)。保存事实与文档经独立复核后，以最终回执封存。
