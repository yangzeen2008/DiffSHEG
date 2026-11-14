# 保护接线候选的CPU负结果与夹具契约定位

日期：2026-10-12；实验：E-234；决策：D-188；记录：R-2026-10-12-077。

E234新增独立backend18/loader19候选，将构造前保护接到源码导入、构造、state加载、终态及清理全过程。唯一受控Torch CPU现场执行13项新控制，结果为9通过、1失败、3错误、0跳过；整轮FAILED_WINDOWS_CPU_RUNTIME_PREFLIGHT，完整接线正例未通过。driver退出码0只表示[实际结果](../../logs/e234_guarded_backend_wiring_cpu_20261012/actual_outcome_v1.json)保存完成，[控制原件](../../logs/e234_guarded_backend_wiring_cpu_20261012/guard_checks_result_v1.json)的失败保持。旧E233的25项控制只保护，不计本轮。

## 候选与实际范围

[backend18](../../assets/development_sampling_source_bound_model_init_backend_v18.py)在源码导入前安装ForwardGuard，成功路径保持到handle.close，失败路径在保护内尝试owned cleanup并finally恢复；清理及日志次因保留，主异常身份不被覆盖。[loader19](../../assets/development_sampling_inference_source_loader_v19.py)保留真实admission17首门，新增导入前后保护实体、尝试次数、编译/线程入口核验及定义期AST策略。两个精确的方法`torch.no_grad()`装饰器允许；其它定义期调用、被装饰forward、类体调用、元类参数及属性/下标赋值目标拒绝。

控制从held backend源码提取未改写的函数/类AST定义执行算法；admission、target、材料、monitor与owned层均为显式synthetic facades，模型为微型真实CPU Module。真实backend模块整体导入、真实能力发行、原native actor接线均未发生。case11执行generated isolated Module的真实_LeafLoader算法并使用可恢复mock_recheck，没有执行完整raw-loader链。九份实际项目源码仅raw观察，其中六叶做AST策略，实际project leaf executions为0。

## 失败及有限证据

保存traceback与绑定源码定位同一个夹具输入错误：v1的`tensor_hash`只接受`type(state) is dict`，而真实Torch `Module.state_dict()`默认返回`OrderedDict`。生产`frozen.nested_tensor_hash`的字典分支使用`isinstance(item, dict)`，本来接受该类型；现场未显示生产backend哈希故障。backend外层checkpoint payload的exact-dict门不是模型state_dict门，不能混同或强转模型快照来掩盖问题。

| 控制 | 结果 | 已到达范围与缺口 |
|---|---|---|
| 01 正常初始化至handle.close | ERROR | loaded_model哈希中断，未取得handle，终态与正常关闭未验证 |
| 02–06 源码、构造器及state前后hook拒绝 | 5 PASS | 吞掉拒绝仍失败、传播拒绝保持、失败清理恢复 |
| 07 终态吞掉拒绝 | FAIL | 同一哈希错误先发生，terminal注入未到达，denials为空 |
| 08 关闭时吞掉拒绝 | ERROR | 未取得handle；观察到的拒绝属于failed_cleanup，不能记handle.close |
| 09 构造主因及清理/日志次因 | PASS | 主异常精确身份保留、次因保存、失败清理一次 |
| 10 handle清理主因及日志次因 | ERROR | 未取得handle；builder失败清理不代表Handle.close |
| 11 generated leaf前后门及sticky失败 | PASS | 缺保护/必需入口拒绝、生成叶正例及捕获拒绝后停止下一叶 |
| 12 admission先于构造 | PASS | facade内顺序与非法输入拒绝；真实issuer未执行 |
| 13 定义期策略 | PASS | generated定义正例及8项元数据负例；六项目叶仅AST观察 |

10份environment forward receipt加1份loader receipt共11份恢复完整、无冲突/错误，保护入口尝试7次、保护区间观察到forward body0。该计数含失败清理拒绝，不证明4个未完成控制的预期终态。后继控制PASS及_ACTIVE恢复核验未显示保护状态泄漏，不能把整轮FAIL改记PASS。

真实Torch 2.1.0+cu121导入一次；平台shell probe保护实际入口1次、原probe body0，原代码绑定及恢复均通过。CUDA Python初始化标志两端false，没有显式GPU查询、实际设备构造、真实checkpoint/数据材料读取、项目model调用或更新。两端标志不代表全程GPU内部活动追踪；19份源码观察不代表完整DLL/ABI闭包。类体提前执行、C/ScriptMethod保存别名、CodeType重建、已有compiled callable、恶意重绑定及native threads仍超出有限保护保证。

## 停止与保存

两份READY和绑定导入握手先于框架执行；worker PID29504、声明descendant PID19060的持有身份保存。Job首次原生Query回读flags0x2008、活动进程上限2、禁止breakaway及144字节布局；完整轮询未见额外成员。失败前跳出，成功路径终态Job限制Query及终态process observations缺失，不能沿用E233前后保持结论；轮询不证明从未短暂创建第三PID。

一次计划停止后，两进程均signaled、exitCode231，Job完整成员为空，四持有句柄各checked关闭一次。共享两秒窗口观察0.0324132秒，cleanup.observed_within_2s=true；整轮失败协议的physical_release_within_2s=false保持，不能授予成功物理释放结论。该清理事实只覆盖两个CPU进程与四句柄，不认证完整DLL/映射内存或VRAM释放。

主体观察2.5794344秒，树RSS峰值413,368,320字节（394.21875MiB），132条API日志；同步API没有硬OS超时保证。5个新源加2个保留保护源共7执行源，另19观察；H1086/46,665,134字节及源码raw/五字段身份前后保持。CPU预算20秒、树RSS1GiB、导出2MiB加64KiB保留、共享清理2秒不变；原900/240/270秒、source128/单项1MiB/总16MiB及output32MiB加1MiB保留不变。

原件绑定：protocol17,053字节/bcfffc5307dfbf04bb243dc3f261882ab9dd8d0f7b6dc2ec5f9f8900837ccd93；actual268,532字节/1ca84d5c442c459c548802632fad4681307ac3ea97c2fa8f61cd19f31dba29c6；runtime148,041字节/d642b4f5f1b9398c967dda79b4fc9e0ce653f056cef635635d8ced5668c229ea；controls72,155字节/699b6ba090387ec1a5e7cda98ea831352840bc23d0a0317b3741e498a71e4635。[独立实际复核](../../logs/e234_guarded_backend_wiring_cpu_20261012/actual_independent_review_v1.json)为FAILED_CPU_GUARDED_BACKEND_WIRING_ONLY。本namespace不改冻结源、不重跑。

## 论文用途与下一步

工作台update/status/check --strict各执行一次，退出码0/0/1，正文标记0、断链0，27开放/214完成，扫描296份Markdown；strict仅列缺致谢及27开放任务。三次CLI之后，保存包装器误用了Python3.9不支持的write_text(newline=...)，导致stderr捕获未落盘。stdout从完整现场打印恢复，[CLI回执](../../logs/e234_guarded_backend_wiring_cpu_20261012/workbench_check_v1.json)明确stderr未知与包装器TypeError，不冒记空stderr、不重跑CLI；总览首条已按本轮FAIL修正。

本轮定位真实框架下的执行器验证夹具兼容缺陷，为同权重、同音频25/50步成本实验排除准备障碍；没有新增质量、加速比或梯度等价结果。正式正文仍88,504字节/SHA256 35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。

下一步独立v2修复dict/OrderedDict契约并增加正负输入控制，在新协议完整重验，不拼接旧9通过与后续控制。随后迁移新native worker/bootstrap/admission/monitor/target/parent/driver及compiler/adapter/producer/proof图，再核framework、真实issuer、fresh/material门，在原预算内取得零forward真实模型初始化正例。当前worker17/bootstrap17仍选择backend17/loader18，E229 ACTfalse、预留原生namespace不存在；完整50步reference、25/50 GPU成本及两组完整梯度仍待。
