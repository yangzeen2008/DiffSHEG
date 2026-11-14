# C-010 当前配对评价context、隔离IO与CPU交接准备

2026-11-07。承接唯一当前步骤，只实现完整评价的新交接；原科学设计及评价数学保持。本轮没有导入Torch／NumPy、读取权重／数组或封存输出、查询GPU、启动研究进程、更新参数、生成动作或计算质量分数。

## 新连接

新增 `assets/c010_antithetic_full_evaluation_scope_v1.py` 与仅允许CPU评分／JSON决定的 `assets/c010_antithetic_full_evaluation_cpu_entry_v1.py`。独立当前family的schema、permit摘要、owner／subject创建身份、nonce、原绝对截止及完整manifest绑定，不借用训练／probe grant。合同构造默认正式启动为false，不发行当前grant、身份或claim。

评价子树固定为当前family下的 `evaluation`，不叠加训练IO。原RuntimeIO的输出规则、bounded writer、24 GiB总量／2 GiB非checkpoint、512 MiB cache、64 MiB日志、风险及决定各32 MiB、16 GiB空闲下限均保留；checkpoint输出继续拒绝。原install只作隔离子树父路径适配，并将原一次super调用显式化以保留原依赖安装。原训练端点从模板读权限中剔除，只加入本family的I／AT e014与原E9；无train／val目录级读取权限。

当前family all30映射完成才调用原capture路径／大小／SHA核验并解锁标签；风险和评分还必须核对同一解锁token。CPU评分限原30个唯一case／track的当前输入路径，全部完成才接一次JSON消费者；失败消耗该尝试，不进入其它角色或重试。CPU子入口不能运行模型worker，原producer和consumer在IO安装后才进入。

沿用原六个评价阶段上限，合计4380秒仍夹到本角色4200秒与owner总截止；阶段重入不能续时，超时不能靠切换阶段续期。CPU等待循环通过当前context.check刷新真实主worker的RSS／已初始化CUDA allocator观察，原资源检查也保留。旧CPU transport的树RSS保护只替换为既定16 GiB，没有增加资源。

额外修复一个必要连接：原port在首次生成phase之前不一定调用backend._check，故新适配只在原 `backend = CurrentEvaluation(...)` 后加入 `context.backend = backend`；其余原port AST逐节点保持。这样第一次phase和随后CPU等待均能找到当前backend，不依赖首次模型调用偶然触发绑定。

## 验证及停止记录

9组新增CPU控制覆盖当前schema／4200截止／manifest及只读端点、隔离IO、子树install、当前all30解锁、阶段截止、30＋1 CPU交接与等待遥测、失败不重试、CPU入口、首次phase前backend绑定。所有资源、身份、计数、transport和执行器均为合成对象；没有实际进程或审计钩子安装。原capture文件SHA核验在fixture中stub，沿用旧实现，未重复该检查；返回的24768等数值是fake声明，不是实际调用证据。

首个CPU fixture在第8组第二个模拟child入口STOP：producer会给其独立进程设置sys.argv，fixture却在同一解释器连续模拟两个child，未为第二个重置argv。已保留初版fixture及停止说明。前7组完成依据到达该traceback位置和此前断言的控制流推导，**不是另一次完整成功回执**；没有重跑它们。只给各模拟child恢复独立argv后，第8组定向增量通过；生产入口无需修改。第9组首次phase绑定独立通过。原8组训练作用域及旧数值研究／smoke均未重跑。

## 来源及剩余准入

旧53份运行来源和此前元数据保持；两个新模块与从旧元数据pin核对的 `c010_saved_endpoint_evaluation_runtime_v1.py` 纳入候选后共56份。三个新fixture另存绑定。只读取旧评价启动方案的metadata模板并去除旧端点／激活身份，未读取其旧科学输出或复用旧claim。新的 `definition_v1_prepared.json` 不含当前端点、closure、nonce、owner、permit、protocol或grant，不能执行完整对照。

仍缺完整owner／worker入口与登记、发行截止的独立监督、跨两训练组及评价的共享32 GiB额度、当前端点／closure发布和完成／退出回读绑定。旧评价较严子限不能当作family quota；10个文件各3 GiB加partial可能超32 GiB时必须STOP。48 GiB仅启动可用空间门，不授予48 GiB写入。

下一只接这些完整owner交接并作新增必要集成，不再重做本轮context／CPU角色研究、旧smoke或质量短面板。原两组各五轮／755更新、训练6020前向与VJP／1510更新、完整评价24768前向、五核心与2890成本门、10800秒不变。当前没有新增AT抖动、幅度、姿态、表情或协调的质量证据；正式完整对照仍需在具体工件及准入齐全后取得明确启动授权。用户有条件训练许可保持。

证据：[准备定义](../../logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1/definition_v1_prepared.json) · [56来源绑定](../../logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1/preserved_bindings_v1.json) · [控制范围及证据边界](../../logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1/control_summary_v1.json) · [fixture停止说明](../../logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1/fixture_stop_v1.json) · [仅入口增量](../../logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1/entry_delta_v1.json) · [首次phase绑定增量](../../logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1/attachment_delta_v1.json) · [资源及剩余准入](../../logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1/plan_v1.json)
