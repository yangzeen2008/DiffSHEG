# 后端引用释放与分段清理诊断

日期：2026-10-11。R-2026-10-11-036，E-194，D-147。

本轮补齐真实后端后续接入所需的引用释放实现。原Monitor持有model、hook handle、hook字典和callback的强引用，cold backend的资源闭包又捕获core；原core.close删除自身model仍不足以解除这些持有者。新Monitor v3、独立资源reader和full backend v2采用分段清理；实际GPU入口仍拒绝，当前默认执行器未切换。

顺序为原pair一次消费、原hook移除及原容器缺席验证、Monitor四个强引用解绑、逐个条件容器与core已知资源引用释放、相关函数帧返回、gc、empty_cache、synchronize、终态检查。每个阶段失败后仍尝试后续阶段，首发异常对象和secondary保留；不续墙钟、不重置allocator高水位。存活模型的原hook容器或原ID晚期篡改仍拒绝CLOSED。

首版唯一53项控制为52 PASS、0 FAIL、1 ERROR、0 skipped，整体FAIL：root默认导入测试的exec环境漏传`__file__`，触发NameError；4个诊断案例均未进入。原源码、协议、控制回执和失败记录全部冻结，不改成PASS。新driver v2和单项检查v3仅补齐exec环境，唯一补测1项PASS，关联原52项后共53项不同有效控制，未重复原52项。原16份源码绑定及生产清理实现未因补测改动。

控制覆盖原model/hook被替换、begin与finish连续失败、条件容器损坏、初始化未bind及bind后资源检查失败、晚hook篡改、重入、首错/secondary，以及factory在重型导入/材料/调用者回调前拒绝JSON、bool和fixture对象。正常private full adapter的CPU protocol double也经过initialize、prepare ownership与close；没有Torch或DiffSHEG推理。

4个新CPU生命周期案例各执行一次，全部符合预期；每例独立CPU body和hook各1次、清理各1次，已知core和条件引用均解绑，调用者保留的条件字典也清空。

| CPU案例 | 模拟cache / sync阶段原model弱引用 | 原始错误 | 清理终态 |
|---|---|---|---|
| 仅后端拥有模型 | 死亡 / 死亡 | 无 | CLOSED |
| 调用者额外持有模型 | 存活 / 存活 | 无 | CLOSED；外部引用未释放 |
| 原sample错误加cache secondary | 死亡 / 死亡 | 原ValueError对象与OSError secondary保留 | CLEANUP_FAILED |
| 原hook.remove错误 | 存活 / 存活 | 原OSError对象和hook缺席验证secondary保留 | CLEANUP_FAILED |

最后一例确实观察到模型仍存活，不能补释放成功。错误traceback、调用者别名，以及冻结scheduler窗口帧中的prepared/prediction和中间张量可能继续持有对象。本轮只证明已知Python引用的处理顺序与错误事实，没有真实CUDA调用，也未证明物理显存归零；最终worker退出及所属Job清理由后续现场监督器核验。约2–4毫秒CPU清理耗时仅为合成诊断，不是GPU清理效率或模型成本证据。

新driver只配置冻结CPU helper的新namespace与单项TESTS，不修改旧磁盘源码，不升级capability。源码独审绑定18份源码和1份解释器文件，不宣称完整Python ABI、stdlib或OS闭包。实际独审对已保存回执、代码路径及raw SHA关联复核，不冒充重新现场观察weakref或物理CUDA。6418份保护历史共326458649B全raw SHA前后保持，包括首版整体FAIL。正文88504B、SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`保持。

与论文的关系是避免零更新25/50步完整自身历史比较受资源残留或清理错误污染，属于实验执行可靠性。本轮无新动作输出、质量、真实采样成本或梯度科学结果。GPU启动、Torch/DiffSHEG模型调用、真实CUDA API、optimizer更新、原生任务启动和科学数组解码均0；质量NOT_EVALUATED，formal margin NOT_SET，旧VJP FAIL/完整梯度0/2、训练NO_GO保持，正文和默认推理未改。

下一项仍是fresh GPU六proof/finalseal、完整source closure、原生parent/worker具体capability、actual Monitor构造和独立真实完整50 reference issuer。新full backend v2准备了引用管理，旧scheduler/coordinator默认调用链没有自动切换，CPU控制和旧E184期限均不签发真实GPU权限。

证据：[原整体FAIL控制](../../logs/e194_owned_backend_cleanup_20261011/control_receipt_v1.json)、[原失败回执](../../logs/e194_owned_backend_cleanup_20261011/controls_failure_receipt_v1.json)、[新协议](../../logs/e194_owned_backend_cleanup_20261011_v2/protocol_v1.json)、[源码独审](../../logs/e194_owned_backend_cleanup_20261011_v2/source_peer_review_v1.json)、[唯一单项补测](../../logs/e194_owned_backend_cleanup_20261011_v2/control_receipt_v1.json)、[52+1关联](../../logs/e194_owned_backend_cleanup_20261011_v2/control_union_receipt_v1.json)、[四案例终态](../../logs/e194_owned_backend_cleanup_20261011_v2/actual_outcome_v1.json)、[独立实际审阅](../../logs/e194_owned_backend_cleanup_20261011_v2/actual_independent_review_v1.json)。上一轮见[R035](2026-10-11-full-cpu-dispatch-lifecycle.md)。
