# 原生进程角色账本与保存事件复核

日期：2026-10-12；实验：E-207；决策：D-160；记录：R-2026-10-12-049。

本轮完成一个纯元数据的事件级角色检查器，8项新CPU控制一次全部通过，并对E206保存的209组pre/post Continue事件完成一次复核。新原生目标、Torch导入、模型调用和更新均为0。E206默认导入的MemoryError、整体FAIL及root exit2保持；模型初始化正例尚未取得。

这是重新进入论文实验前的执行器准备。论文需要完整50步参照及25/50步同条件采样、真实GPU成本和梯度复核；仅放开“Job只有一个进程”的旧门不能保证短命子进程的身份。本轮把必须核对的CREATE暂停、出生、父子关系和退出协议写成可验证组件，尚未接通实际canonical入口，也没有新增模型质量、GPU效率或梯度结果。

## 旧入口为何仍关闭

E204父进程在`development_sampling_native_model_init_parent_v4.py:296`要求Job成员至多为原worker；worker bootstrap的`_check():533`要求恰为当前worker。旧启动flags为12（SUSPENDED、DETACHED），监督器成员读取只有PID/RSS轮询，无法覆盖两次采样之间创建并退出的进程。E206新诊断看到了Python→cmd版本查询→conhost，但不能反向修复E204当时的成员身份或失败原因。

[Microsoft调试事件契约](https://learn.microsoft.com/en-us/windows/win32/debug/debugging-events)说明CREATE事件在新进程执行用户态代码前发生，受影响进程须等待Continue才继续；[WaitForDebugEvent](https://learn.microsoft.com/en-us/windows/win32/api/debugapi/nf-debugapi-waitfordebugevent)还要求创建调试进程的同一线程接收事件。由此，本项目完整生命周期策略需要从当前启动开始的事件泵，在CREATE暂停时核对身份后才Continue。这是项目接线选择，不是一次PID快照可替代的证据。

E206的DebugRuntime自行创建1GiB Job并改变调试所有者/启动方式，不能直接借用其实例代替E204原4GiB Job。下一版必须接原所属Job、原root出生/句柄、原QPC期限和停止/清理协议。接线未完成前，旧初始化入口继续关闭。

## 新组件与固定契约

[角色账本](../../assets/development_sampling_native_process_roles_v1.py)只有copy和ntpath依赖，没有文件I/O、native/API、进程、Job、框架或模型入口。`NativeRoleLedger`接收闭合7键profile：root PID、native birth、映像路径、parent PID、完整raw commandline、System32目录、原Job handle。该profile是外部提供的元数据，账本自身不认证其来源，也不签发执行权限。

`observe_before_continue`要求连续事件序号、完整capture、0次Continue/False、已声明线程和同一非回退时钟流。CREATE检查原13条有序API记录：非继承owned query duplicate、同句柄PID/出生/存活前后夹持、native映像路径、内部NT0父PID、内部NT60完整UTF16 raw字符串、原Job归属及RSS字段；partial、未知类型、缺失查询或silent fallback拒绝。bool不能充当PID、birth、handle或其他整数。

固定角色只允许ROOT→一个`System32\cmd.exe /c "ver"`→一个`System32\conhost.exe 0x4`，conhost原raw路径前缀为`\??\`。路径按Windows大小写规范化核对完整绝对路径，拒绝SysWOW64、仅文件名、相对路径、额外命令或参数。新child要求同次账本中已验证且仍存活的parent PID及parent birth，child birth晚于parent；PID或birth历史复用、额外cmd/conhost及未知Job成员均拒绝。

已经验证的conhost可以在cmd EXIT/Continue之后仍存活。E206实际保存了worker+conhost的收尾成员集合，因此每次成员核对不能要求所有祖先仍live；相反，cmd退出后才出现的首次conhost CREATE必须拒绝。这两个情形由专门控制区分。

`observe_after_continue`仅接受相同pre事件加一次成功原Continue；EXIT还要求同birth、同owned query、相同native退出码及三条checked Close记录，关闭后last_error6。借用的OS debug句柄按EXIT/Continue契约处理，不当作库owned句柄手动关闭。首个异常对象保持黏性，后续正常数据或空Job不能清除失败。

事件上限10,000，角色上限3。本轮`require_complete`明确要求这份三角色trace的所有CREATE→EXIT→Continue配对，没有pending、live或未关闭query；不是对任意新运行声明必有三个进程。root exit0或2可以形成完整角色元数据，child须exit0；root exit2不能变成导入PASS。账本公开状态没有防篡改能力，任何receipt始终是元数据结果。

原生NT查询属于兼容性边界；[Microsoft NT查询说明](https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntqueryinformationprocess)提醒内部结构/API可能变化。NT60不可用或字段不完整时不降级放行。E206没有保存当时cmd/conhost映像文件SHA及五字段身份，因此本轮只核对已保存的同句柄native路径及raw参数，`image_bytes_authenticated=False`，不补写历史映像内容认证。

## 唯一控制与保存事件复核

[新8项控制](../../tests/regression/development_sampling_native_process_roles_v1_checks.py)使用原E206两件raw的固定SHA模板，仅在内存副本构造拒绝案例；不运行旧7方法、Torch导入或Win32目标。覆盖完整三角色及root exit2的权限边界、未知/partial/缺CREATE、typed整数与出生/PID复用、完整路径与参数、UTF16/NT0/NT60/Job篡改、Continue/EXIT/query Close与黏性首因、合法conhost收尾与新孤儿拒绝、纯接口和固定预算。

[CPU控制回执](../../logs/e207_native_process_roles_20261012/control_receipt_v1.json)保存唯一unittest process return0、8个精确ok header及末行OK；汇总使用splitlines消除CRLF，旧错误汇总不覆盖。[源同行](../../logs/e207_native_process_roles_20261012/source_peer_review_v1.json)为非作者的14项检查，绑定当前3源和协议，控制前通过。同行曾误读UTF16异常包装，回读冻结171–174行后撤回该误报，未修改冻结源码或执行测试。

[新driver](../../assets/probe_development_sampling_native_process_roles_v1.py)默认describe无目标调用；prepare/controls/replay分别为固定行政动作。controls及replay各一次独占消费标记，raw出版使用xb、flush、fsync和上限，异常保存partial及FAIL，不自动重试或覆盖原件。新控制和保存事件复核均成功，未走异常备用路径。

[保存事件复核](../../logs/e207_native_process_roles_20261012/saved_replay_v1.json)为74,138字节，SHA256 `67590bb3dfdb081f9bf911530f6e536aec4a2fcfa2d67d7d44385f5d0bf8df71`，状态`PASS_SAVED_EVENT_ROLE_REPLAY_ONLY`。绑定原preContinue NDJSON和E206 actual的final事件，209组逐序pre→post变化只允许Continue及EXIT关闭字段，三组均完整配对：

| 角色 | PID / native birth（100ns） | CREATE / EXIT序号 | parent / exit |
|---|---|---|---|
| ROOT | 7788 / 134362150317670999 | 1 / 209 | 13988 / 2 |
| CMD_VERSION_QUERY | 31816 / 134362150337043005 | 88 / 139 | 7788 / 0 |
| CONHOST | 26704 / 134362150337187471 | 92 / 145 | 31816 / 0 |

成员接口使用事件生命周期生成的synthetic live投影，在每组pre/post各核对一次。这不是新原生成员查询。E206五组actual member census另存，但不同对象perf_counter没有保存epoch桥接，故不与事件时间逐点对齐；`member_sets_joined_to_event_times=False`。历史PID、birth、System32路径和Job数字不授权任何当前新进程。

[保存复核同行](../../logs/e207_native_process_roles_20261012/saved_replay_peer_review_v1.json)由非作者完成16项只读事实核对，独立按raw字段重算配对、全部209条history及synthetic成员投影，不执行账本、测试或任何目标，结果PASS。[root事实复核](../../logs/e207_native_process_roles_20261012/root_facts_review_v1.json)绑定该同行、原控制/保存复核及全部保护材料，同样只接受元数据范围。

## 材料保护与论文范围

新三源共72,481字节。协议保护190份唯一文件共11,683,554字节，全部按完整raw SHA及五字段identity复核，涵盖E206原21归档文件、5源、7 core、继承57项、R048，另核对E204原93源和8运行时声明。重叠项去重，不称重新核验全部6,909历史文件、第三方包/DLL闭包或sealed holdout。R048原文及旧失败保持；仅更新本轮工作台索引。

正式正文仍88,504字节，SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`。quality `NOT_EVALUATED`、formal `NOT_SET`、旧VJP `FAIL`、完整梯度0/2、训练`NO_GO`保持。元数据角色PASS不证明Torch成功、模型初始化、原生资源释放新案例、真实GPU零更新成本、梯度等价或质量收益。

工作台更新后为27开放/186完成任务、268 Markdown、正文标记0、断链0；status exit0。严格check exit1，仍缺致谢及27开放任务，不称整本论文检查通过。工具源码保持，update生成旧推荐后手工更新DASHBOARD到D160。新记录及七项索引共八件文档纳入本轮文档同行和最终归档。

下一项是统一迁移bootstrap、parent、worker、driver、admission、monitor、target、backend和source loader，新增绑定当前CREATE事件的观察泵及原Job角色策略；保留原停止路径、cleanup共享期限和原句柄账，不给cleanup增加正常准入门。执行权限仍只能由真实所属会话和独立准入链产生，不能由本元数据对象产生。完成新控制/独立复核后，再使用原240秒/4GiB/0 field初始化预算取得正例，随后完整50 reference及25/50同条件主线。900秒、10,000 field、2GiB CUDA、8GiB host、32MiB导出总预算不扩大，不启动正式训练或读取sealed输出。
