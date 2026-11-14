# E163：端点分量保存、CPU累加复核与执行准备

记录：R-2026-10-11-002；实验E-163；决策D-114。承接[E162真实负终态及六map复核](2026-10-11-combination-diagnostic-target-execution.md)，本轮继续推进限定为版本化协议、资源核算与CPU准备。**FROZEN_CPU_PREPARED_NOT_EXECUTED**：统一92/92 CPU检查通过，协议与原97+新增13份绑定资产已冻结；没有新的研究GPU运行、E9反序列化、权重更新、质量结果或训练授权。E162原cold失败、self未开始、完整0/2的结果保持，R001/R006/R007及D113历史不改写。

## 分量观测与物理保存方案

E162已经证明原梯度bitwise一致，差异先存在于weighted，保存的total合成没有额外不一致；六张最终map没有八项端点原始梯度，不能区分GPU VJP算术与CPU参考累加。E163因此保存既有八次reference端点VJP返回的CPU数据，借用只读数组并立即流式写出，不增加VJP、场调用或梯度图。

新[runtime观察器](../../assets/rollout_component_diagnostic_runtime.py)在私有命名空间编译并校验原E162字节，只包装该私有实例的既有VJP返回入口；不替换torch/autograd或共享模块全局。原runtime仍计算、比较六张最终map；物理资料只保存两路径original/weighted共4map及八个端点map，共12map。两张total不另存raw，而从保存的original/weighted按float32合成，并独立核对worker的total字节摘要。派生total与raw total捕获是不同证据层，不把摘要观察称为新raw。

| 资源契约项 | 上界与范围 |
|---|---|
| 参数覆盖 | 552份参数、每map156042224坐标，完整有序layout SHA绑定 |
| 一张完整float32 map | 624168896字节 |
| 物理梯度资料 | 12map、最多6624个NPY文件，raw最大7490026752字节 |
| 加header/metadata/两路径输出预留 | 7651376384字节，8GiB原export cap内余量938558208字节 |
| CPU梯度存储预算 | 8GiB不变；六map runtime加一个当前端点的保守上界4370230848字节；不保留八个完整live map |
| GPU执行范围 | 仅Scott/144123/cold_start、完整RK4/50；1800秒、9600次场调用、0更新 |
| 额外预算 | 无额外VJP/call、重试、延期、容差放宽或self自动续跑 |

资源数字来自[独立JSON契约审计](../../logs/rollout_component_diagnostic_cpu_20261011/resource_contract_audit_v1.json)，是保存方案上界，不是新GPU实测占用或运行成本。直接保存旧六map加八端点需14map，仅raw就超8GiB原导出上限，故采用12map物理方案。统一CPU运行前后再次核对原97+新增13份源码及5份历史记录/协议身份，全部保持。

## CPU纯数据累加分析

[新分析模块](../../assets/rollout_component_accumulation.py)仅处理身份已验证的float32数组，不导入torch/models/trainers、反序列化模型或使用GPU。分析前后逐数组重核raw内容SHA、dtype/shape、完整参数及端点身份；None表示已观察断连，缺失/未计算不能写成None。它可逐参数流式处理完整layout，也要求显式selected名单；局部参数分析不被汇总为全量结论。

参考源码实际顺序是首项`clone().mul_(.125)`，后项`add_(value, alpha=.125)`。模块分别报告split-float32与one-round alpha-add两种描述性重放对fresh的bitwise匹配，以及reverse/pairwise累加；不预设NumPy完全复现torch融合行为。原门仍按float32、reference=fresh、atol1e-6/rtol1e-4逐坐标检查，替代累加顺序不替代原门。

普通float64累加不能无条件称为精确八项和。模块给全坐标向外舍入的误差界和按fresh原允许差计算的残差区间；只有保守53-bit证书或已声明有界整数dyadic oracle实际覆盖的坐标进入exact_sum32比较。oracle默认全调用最多4096坐标，完整复核传0，未覆盖坐标明确unevaluated。每块输入最多1MiB、单分析300秒/8GiB；父复核可通过回调传入全程资源门，不能每参数重置逃过总deadline。

21项[CPU手算与负控制](../../tests/regression/rollout_component_accumulation_checks.py)全部通过，见[最终当前回执](../../logs/rollout_component_accumulation_cpu_20261011/cpu_checks_1791650411060310900.json)。覆盖2^27+8−2^27抵消、宽指数float64抵消、normal/subnormal ties-to-even、tiny tail双舍入、原方向near-zero门、None/connected-zero/signed-zero、身份篡改、分析中篡改、有限值、分块、共享oracle限额及父deadline/RSS。初始psutil缺失与Windows时钟粒度夹具失败回执保持；模块已改用跨平台标准库RSS观察，时限夹具控制被观察时间。

[262144坐标单次CPU成本样本](../../logs/rollout_component_accumulation_cpu_20261011/synthetic_cost_receipt_1791650412171411900.json)使用八种预声明尺度、固定seed、oracle0，耗时0.109秒、RSS峰值57802752字节。按坐标线性外推156042224约64.88秒，**不包含完整资料I/O、逐文件身份及552参数编排，不证明真实复核能在300秒内完成，更不是GPU成本或训练吞吐**。本轮没有执行156M坐标新端点分析，因为尚无新的真实GPU端点资料。

## 最终CPU检查与协议冻结

[统一最终回执](../../logs/rollout_component_diagnostic_cpu_20261011/final_checks_1791650853900518700.json)记录六个新增测试模块共92项全部通过，0失败/错误/跳过；unittest执行55.422秒，完整父进程61.25秒，见[原始日志](../../logs/rollout_component_diagnostic_cpu_20261011/final_checks_1791650853900518700.log)。前后115份身份记录相同，其中97份旧绑定、13份新增绑定和5份历史；real_gpu_executed=false、checkpoint_deserialized=false、optimizer_updates=0。以下数量是统一92项的分组，单项历史重查不另计覆盖。

| 范围 | 当前已确认结果 |
|---|---|
| 纯数据累加 | 21/21通过，0研究VJP/call/更新 |
| 资源与身份契约 | 10/10通过，见resource_contract_audit_v1 |
| CPU合成runtime | 11/11通过，包含基础10项和真实writer集成1项；先前scalar shape错误和后续list/tuple布局兼容错误均留档，不改production layout |
| 资料writer/verifier | 26/26通过，含真实small NumPy分析集成；初始sticky stop/计数/梯度摘要一致性负控制失败留档，最终修复并重跑 |
| protocol | 7/7通过，包含冻结身份与默认入口边界 |
| runner | 17/17通过，含默认只校验、显式execute、mock supervisor、首因/secondary与ResourceStop；没有真实supervisor/GPU运行 |
| 新协议与13份追加源码 | 已冻结110份总绑定，原97份字节保持；默认入口`VALIDATED_NOT_EXECUTED`、0更新，无checkpoint反序列化 |

保留[资料层初始审计](../../logs/rollout_component_diagnostic_cpu_20261011/component_evidence_initial_audit_v1.json)、[资料层26项独立通过回执](../../logs/rollout_component_diagnostic_cpu_20261011/component_evidence_checks_final_v1.json)、[runtime v2原失败](../../logs/rollout_component_diagnostic_cpu_20261011/runtime_cpu_checks_v2_receipt.json)、[集成形状修复后单项复核](../../logs/rollout_component_diagnostic_cpu_20261011/runtime_cpu_integration_recheck_v3_receipt.json)、[统一75项首轮失败](../../logs/rollout_component_diagnostic_cpu_20261011/combined_cpu_initial_v1.json)及[runner v1失败](../../logs/rollout_component_diagnostic_cpu_20261011/runner_cpu_checks_v1_receipt.json)。[runner v2](../../logs/rollout_component_diagnostic_cpu_20261011/runner_cpu_checks_v2_receipt.json)17项通过、4.421秒；其夹具误把max_cases当supervisor预算字段已改用单一有序case_id，不改变执行预算。统一92项最终通过才代表同一封版版本的组合检查结果。

新[协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_component_diagnostic_v1/protocol.json)SHA256为`2b651b181f1b9988dae8a5960345e0f7f437c9452b16325de820dc00c496101c`；status=`FROZEN_CPU_PREPARED_NOT_EXECUTED`，继承E162协议身份并绑定13份新增源码。新入口为[prepare](../../assets/prepare_v5_rollout_component_diagnostic.py)、[run](../../assets/run_v5_rollout_component_diagnostic.py)、[verify](../../assets/verify_v5_rollout_component_diagnostic.py)，新资料层为[writer/verifier](../../assets/rollout_component_evidence.py)与[资源契约](../../assets/rollout_component_evidence_contract.py)。默认run仅校验，无研究执行；科学与质量状态仍false/NOT_EVALUATED。

## 下一步与证据边界

CPU准备、默认校验和统一身份冻结已完成。后续新GPU分量诊断另列开放任务，须先核对目标空间、源资产与新包及实际执行范围。**本记录没有启动或授权E163真实GPU执行**；实际GPU终态与完整回收应另建记录，不补写为本轮CPU结果。已有E162错误门和完整0/2保持开放，未来端点资料即使有效仍需按原门给科学失败/通过状态。

八项原始端点可以量化reference累加舍入及combined与分量VJP参考之间的剩余差异；两条浮点路径不能单独证明哪条数学上正确，也不能唯一归因到某个GPU网络算子。继续保留quality=NOT_EVALUATED、training未授权/NO-GO，不选择科学lambda、更新、pilot、长训练或读取sealed输出。
