# C-010 新学习路径首次零更新验收STOP：依赖装载遥测停滞，身份开销修复仅CPU准备

2026-11-07。本轮用户“继续推进”承接[已明确的单次4前向／4VJP／0更新验收](2026-11-07-c010-antithetic-probe-role-services.md)。新增一次性激活桥并启动一次新owner；**该尝试在I组依赖装载阶段STOP，未完成模型验收，未启动AT。** 原尝试、claim、nonce、源码和null原始计数保持，没有自动重试、训练、生成或评分。

## 实际发生了什么

新桥只接受原准备定义加上自身源码／读取路径，固定4／4／0且生成／评分关闭；两项新的CPU范围检查通过，原定义／读树／资源不能借激活扩大。原公开准备入口未改，启动采用新的独占根及当前指令记录。

装载前只读GPU快照为RTX4070 SUPER、总12282 MiB、空闲10443 MiB；10 GiB GPU空闲及16 GiB主机／8 GiB磁盘门通过。它不是模型运行的显存峰值或资源预留。

I组完成实际worker登记，owner起点与身份绑定通过。资源遥测只发布了初始第1份：RSS30416896字节、CUDA分配／保留0。随后依赖装载未推进新遥测，触发原60秒freshness门：

`LearningStop: Current worker resource telemetry stale`

总owner约62.140秒，最大观察进程树RSS385806336字节，清理无错误，3个登记创建身份全部退出。原owner结果为`STOP`，不能因清理成功或进程exit0就判验收通过。AT目录不存在，诊断快照0份，未生成或评分。

## 计数与停点证据

worker被监督终止前没有返回终态，因此原 `observed_native_counters=[null]` 原样保留，不补成原生0。I组`cold`根目录尚未创建；源码中该目录在NumPy／Torch依赖导入之后、原模型／dataset／Adam恢复之前创建。结合唯一初始遥测及无冷恢复／快照工件，**本次模型构造、研究前向／VJP为0由停点和源码推导**，不是完整worker计数回执。

这不意味着“未尝试导入Torch”：子进程确实停在依赖导入路径；父进程及后续CPU诊断未导入Torch。没有原研究模型、原权重／训练数组装载、优化器构造或参数更新发生。CUDA0仅是末次初始遥测，不冒充全程峰值证明。

## 已确认的身份校验开销

在不导入Torch、不启动研究worker的CPU诊断中，重现了`ProbeLease.check`每次文件访问调用`actual_identity`，继而完整枚举Windows祖先链的路径。一次12样本测量的中位耗时约45.134毫秒；后续同轮对照为48.108毫秒。实际被停止worker的一次被动CPU快照为user约2.875秒、system约45.297秒，支持系统调用开销这一解释，但没有采集完整import逐文件trace，不能把所有耗时严格归因于唯一函数。

明确的直接STOP原因是**60秒没有新资源遥测**；已确认的可改进开销是高频完整祖先枚举。此结果不能评价FM抖动、训练充分性、目标匹配或候选的质量。

## 独立v2修复准备：不改v1，不放宽期限

新增`c010_antithetic_probe_identity_v2.py`：登记／worker绑定时完整验证实际祖先关系；每次后续访问仍核对当前worker PID／创建时间、owner PID／创建时间与存活，保留创建时的所有权谱系，不为每次open重扫整条祖先链。owner端继续发现和核对登记进程，不修改60秒遥测门、stage／总截止或资源上限。

两项新的CPU检查通过：一次完整绑定、逐次身份检查；worker创建身份变化、owner身份复用或死亡均拒绝。相同12样本对照，新provider中位约0.05655毫秒，最大约0.08430毫秒。**这只是身份provider的CPU测量，不是Torch装载、模型VJP或完整验收加速的实测。**

新增`c010_antithetic_probe_once_v2.py`只在私有globals替换provider、入口路径及两份新源码绑定，owner／child的code object与v1相同，数值体未改。额外CPU绑定检查通过；v1 namespace及消费过的角色不改。v2定义／上下文另存，当前`user_instruction=null`、`activation_created=false`，默认拒绝执行。它不是对已结束尝试的后台重启。

## 当前决定

首次真实尝试到此结束，状态继续STOP；没有4前向／4VJP完成证书。身份开销修复已完成CPU准备，但尚未证明新的真实通路能通过。原两个固定录制的方差结果、旧质量代价和训练限制不变。

下一只考虑这个独立v2、同一4／4／0范围的单次验收，不扩batch／噪声研究、不追加同类接口套件，不延长截止、不调用优化器step、不生成或评分。本轮不启动v2，也不发起训练确认问题；当前没有运行队列。

证据：[原owner STOP](../../logs/c010_antithetic_zero_update_real_20261107_once_v1/owner_result.json) · [I组监督及原null计数](../../logs/c010_antithetic_zero_update_real_20261107_once_v1/stage_I.json) · [新激活范围CPU检查](../../logs/c010_antithetic_probe_activation_CPU_20261107_v1/new_activation_checks_v1.json) · [身份开销与新provider CPU检查](../../logs/c010_antithetic_probe_stop_readback_CPU_20261107_v1/identity_fix_CPU_v1.json) · [独立v2私有接线检查](../../logs/c010_antithetic_probe_stop_readback_CPU_20261107_v1/v2_binding_CPU_v1.json) · [未激活v2上下文](../../logs/c010_antithetic_probe_stop_readback_CPU_20261107_v1/context_v2_NOT_ACTIVATED.json) · [本轮收束](../../logs/c010_antithetic_probe_stop_readback_CPU_20261107_v1/completion_v1.json)
