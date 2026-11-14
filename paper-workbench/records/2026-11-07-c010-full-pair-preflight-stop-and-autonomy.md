# C-010 正式启动预检STOP及长期自主执行规则

2026-11-07。用户已明确启动I／AT各755步、完整自动评价、总上限3小时的这一次正式对照，并再次要求不需人工参与、永久更新loop默认。授权原话已保存在独立start_AUTHORIZED_v1.json，未修改默认审阅模板。59来源启动前核对保持。

本次真实执行已消费 `logs/c010_antithetic_full_pair_real_20261107_once_v1/claim.json`，owner在0.125秒因原GPU／主存／磁盘联合预检不满足而STOP；stages为空、native列表为空、更新认证0，没有研究worker、模型读取、生成或评分。命令退出码0不是成功，实际结论以owner_result中的STOP为准。原root／claim／STOP保留，不原样重启。

失败后的只读复核：GPU可用9943 MiB，低于原10240 MiB门槛；主存可用19578789888字节和磁盘可用305510350848字节均高于原门槛。原失败分支没有保存当时三项读数，因此当前复核不能冒充原失败瞬间的采样；它证实现在仍存在显存准入阻塞。WDDM枚举只见桌面、浏览器等应用，逐进程占用不可得；没有终止用户应用或降低10 GiB门槛。

已通过正式automation_update更新automation-2为长期默认：既定目标／方案／预算内自主选择推荐方案并执行、监督、评价、修复和收束，不再要求“继续”或重复启动口令；此偏好持续到用户以后更改。移除本次任务的等待确认状态。预算、资源、旧STOP、部分更新认证和不可逆操作边界保留，不等于无限长训或无限新批次。

当前只低频复核资源，不重做接口／fixture／模型smoke，不制造准备轮次。条件实际改变并通过原门槛后，才能在同一已授权任务下自主建立独立身份及必要根路径绑定继续；不复用v1身份，不用重启清零预算。本次总执行预算仍为10800秒，已实际消费0.125秒，剩余10799.875秒。资源等待不运行模型。连续无新证据时停止重复操作并降频等待外部条件改变，不再向用户反复提问。

证据：[原始STOP](../../logs/c010_antithetic_full_pair_real_20261107_once_v1/owner_result.json) · [已授权context](../../logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/start_AUTHORIZED_v1.json) · [资源复核与下次检查时间](../../logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/resource_wait_v1.json) · [持久loop变更回执](../../logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/autonomy_policy_applied_v1.json)
