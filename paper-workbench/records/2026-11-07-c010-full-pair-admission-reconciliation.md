# C-010：完整等成本学习／自动评价的准入核对与合同草案

2026-11-07，承接最小真实训练已通过的8前向／8 VJP／2更新。本轮仅做**源码和小型元数据核对**，形成复用／缺口矩阵、资源核对与具体合同草案；没有加载权重或数组、导入Torch、查询GPU、运行测试、训练、生成或评分。既有51份来源逐字节保持，旧smoke和CPU套件未重跑。

## 已有代码够用的部分，与真正还缺的部分

| 部分 | 当前证据／可直接复用 | 必要新增接线 |
|---|---|---|
| 原数学、随机日程、梯度平均／累积、第一分支BN／RNG提交 | 原CPU工作及真实最小训练已经覆盖；复用原 runtime／BatchPlan／PairSchedule | 不重写数学，不再增加这类观察 |
| 原父点冷恢复与来源文本 | 原字节读取修复的 v4 factory 已真实通过 | 旧 `train_stage_body` 仍引用旧 factory；新私有端口必须绑定已通过版本，不能照旧入口直接启动 |
| 五轮循环与尾批 | `_train_restored_arm` 已有完整 epoch 循环、原尾批权重和 clean_epoch 检查 | 用新的作用域 wrapper 接入完整训练API动作，不重做抽样或累积研究 |
| 五个干净epoch快照 | `TorchPairedRuntime.checkpoint` 已声明原Adam时刻、全部日程／RNG、来源及禁止自动恢复 | 新精确e010–e014写权限、每组5次保存，不能使用最小更新的单次部分epoch文件权限 |
| 三阶段协调与进程控制 | 原 PairCoordinator／StageSupervisor 已有 TRAIN_I→TRAIN_AT→EVALUATE、独立父点、退出后交接及固定e014选择 | 新整轮 owner／grant／完成绑定，不能扩大最小角色或复用已消费claim |
| 生成、风险、质量公式与all30屏障 | 现有独立评价backend及pair评价端口、GenerationBarrier、完整九项风险语义映射可复用 | 绑定本轮新e014端点，不使用旧A／B工件或旧评价permit |
| 当前评价上下文 | 现有Context有阶段、IO、CPU scorer／consumer原语 | 新角色投影、端点只读manifest、标签解锁、当前CPU子进程入口、跨CPU评分期间的真实遥测 |
| 时间与输出 | 现有原语有绝对deadline／共享quota／较严子限制 | 必须明确嵌套范围；不能通过阶段重启或把训练文件放进评价IO树来绕开或误触上限 |

完整训练API上限应独立固定为每组3010 VJP／755次原clip与Adam／5次epoch保存；最小角色故意只允许4／1／1，不能简单取消限制后循环使用。

## 发现的具体接线问题

**整轮循环会再次调用 `budget.stage_start`。** 这段原代码本身已有，但它在冷恢复之后设置本地阶段时钟；新服务必须把预算及监督 deadline 夹到已发行角色的原绝对截止，不能让恢复耗时额外加回2700秒。原owner总时钟全程保持，阶段重新进入不得增加预算。

**评价不能继承训练／probe 的IO守卫。** 训练守卫本来就拒绝captures、metrics等输出，叠加到评价IO后仍会拒绝合法评价。评价需要独立context和IO安装；训练端点在其树外作为精确只读输入，不能复制进评价输出树再当成当前训练工件。

**CPU评分期间也要保持主评价worker的遥测。** 现有 `CurrentEvaluation._check` 转给services，而旧PublicationBackend原 `_check` 才会调用context资源观测；CPU角色等待路径主要调用Context.check。新context／services必须把这些路径接到真实观测和同一角色／总deadline，不能在生成结束后让60秒新鲜度门失去更新，也不能用期望数值代替观测。

**旧评价阶段上限合计4380秒，不等于授予4380秒。** 其 `enter_phase` 已将每段截止夹到 worker_active_deadline。完整设计只分配4200秒给评价，新角色deadline须为 `min(eval_start+4200, owner_total-cleanup)`；保留各子段上限及完整面板，不延长到4380秒，也不删生成／评分项目凑成功。

## 资源合同核对

保留既有完整学习静态提案：RSS16 GiB、CUDA allocated10／reserved11 GiB、family总输出32 GiB、单checkpoint3 GiB；原设计总10800秒＝准备／发布900＋I2700＋AT2700＋评价4200＋清理300。最小真实训练的 running-peak 样本和退出证据可作生命周期支持，不能把64.843秒直接乘755当稳态耗时或把短通路当作完整训练验收。

按本次快照和原父点中较大的单文件1,878,148,394字节投影，两个组共10个epoch文件约18.781GB；加一个3 GiB暂存约22.003GB，低于32 GiB family cap，尚有约12.357GB供其它工件。**这是文件大小场景，不是最大值证明。** 如果10个文件都达到各自3 GiB上限，再同时计入一个暂存就是33 GiB，超过family 32 GiB；共享quota必须STOP，不自动扩容。不能声称所有独立子上限都能同时用满。

评价旧IO另有total24 GiB／non-checkpoint2 GiB、cache512 MiB、logs64 MiB、固定风险和质量决定各32 MiB的较严限制，保留在**独立评价子树**内；不把训练权重计入这个non-checkpoint子树。其运行期磁盘空闲下限为16 GiB。

为覆盖family最多32 GiB写入与旧评价要求16 GiB空闲，草案提出启动时磁盘至少48 GiB的**更严格可用空间门**；这不授予48 GiB写入或资源预留。保留初始GPU10 GiB／主存16 GiB门槛，执行时仍需动态资源保护。本轮只读磁盘可用307,380,101,120字节，满足48 GiB候选门，但不是未来可用空间承诺；没有查询GPU。

## 具体草案与当前决定

机读草案固定原方案：每组原E9／Adam1510、完整九项／原detach、FP32／LR2e−5／clip0.5、epochs10–14、38468 train窗、batch128／累积2／不丢尾批；各1505微批／3010前向与VJP／755更新／末Adam2265。训练共6020前向／6020 VJP／1510更新；评价24000生成前向＋768风险前向、30份生成回执／评分输入，评价0更新／0 VJP；总30788根调用。

原五核心、全部2890成本、原5%收益门和严格退化规则、已开放五源两seed、无平滑／限速或新推理改动均保持。只能固定e014端点，所有30份生成先齐全再开标签；不按中间质量挑模型、不增容差，不以这组开发支持认证盲holdout、自然度或总体目标匹配。

当前 `RECONCILED_DESIGN_FOR_NECESSARY_WIRING_NOT_EXECUTABLE`：原科学设计不用重做，但上述新接口尚未实现或验收。没有正式启动指示、角色grant、owner、claim或真实运行root。合同草案是可审阅的工程边界，**不是可执行许可或完成准入证书**。

下一仅先落实独立完整训练角色／API额度／精确epoch文件权限，以及包住现有循环的作用域适配：复用已通过冷恢复、原数学与epoch序列化，并固定绝对deadline；只验证这部分新增行为，不重跑旧抽样／BN／累积研究或再做模型smoke。随后接独立评价context／CPU角色／完整owner与完成绑定。正式10800秒完整对照须在这些具体工件与必要准入齐全后取得明确启动授权，不自动从两次更新扩大。

本轮元数据脚本首版因Python3.9 `ast.unparse` 的循环tuple括号形式使字符串断言失败；已保存该停止说明，改为结构AST匹配后在独立v2命名空间完成。没有科学运行失败、参数更新或重跑旧测试。

证据：[复用／缺口矩阵及函数行号](../../logs/c010_antithetic_full_pair_admission_CPU_20261107_v2/reuse_and_gap_matrix_v1.json) · [资源与嵌套限额核对](../../logs/c010_antithetic_full_pair_admission_CPU_20261107_v2/resource_reconciliation_v1.json) · [未激活合同草案](../../logs/c010_antithetic_full_pair_admission_CPU_20261107_v2/draft_contract_v1.json) · [51来源和既有证据保全](../../logs/c010_antithetic_full_pair_admission_CPU_20261107_v2/preserved_bindings_v1.json) · [首版元数据停止说明](../../logs/c010_antithetic_full_pair_admission_CPU_20261107_v1/metadata_stop_v1.json)
