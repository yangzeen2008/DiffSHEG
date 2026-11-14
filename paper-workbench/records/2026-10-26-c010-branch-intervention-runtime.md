# C-010：DC/AC参数支路干预的独立捕获与自动评分路由已实现，新增CPU26项通过

接续[两个诊断参数包与固定2×2方案](2026-10-26-c010-W32-W544-branch-intervention-design.md)。本轮补齐独立恢复、捕获、32例退出门、一次标签供两组使用、原评分和四角交互计算。**实际模型调用/生成案例/采样/AD/优化器/更新/标签载荷读取均0。**尚未执行真实GPU恢复或32例对照，没有新的保幅减抖结论。

## 具体实现

- [专属协议v2](../../utils/c010_branch_intervention_contract_v2.py)：固定DC544+AC32、DC32+AC544各原16例，共32例/51200场；只开放独立scope，两训练标志始终false。保留原参数来源/输入字节、各自历史和质量门；禁止将混合组件改标为普通W32/W544训练端点。
- [恢复与捕获v2](../../utils/c010_branch_intervention_capture_v2.py)：只加载两个准备好的FP32数组，复制前后核验实际参数摘要，父模型/C32/白化几何不变。raw manifest记录组合身份和每块来源，不含全局absolute_step/endpoint_update或训练快照别名。原34数组格式、噪声、非手臂保护和独立参考/自身历史捕获主体复用。
- [运行入口v2](../../assets/run_c010_branch_intervention_v2.py)：复用原Job/watchdog、逐案例独立GPU进程和图保留到正常退出的收尾方式；32个唯一case nonce/PID及raw齐备才可进入标签门。资源扫描复用已验收的完成后计频/固定目录扫描器，不重复其测试或放宽原数值门。
- [专属评分v2](../../utils/c010_branch_intervention_score_v2.py)：16个原开放开发案例标签各请求一次，分别供两个组合计算原物理指标；实际共32条新指标记录。原E9指标须精确复现，原目标/条件/噪声摘要和目标能量一致。对每组保留原E9五核心及全部局部门、相对W32增量与5%必要纠正强度；不因优于失败W544就晋级。

既有W32/W544两个角点只读复用，不重生成。每项核心和完整局部指标均报告`M11−M10−M01+M00`及两种条件下的DC/AC替换效应，不假设完整自身历史生成可加；没有事后交互阈值或自动选胜者。块替换的有限效果不等于“只训练某块将到达同一点”，也不是全局目标/架构根因证明。

## 新增CPU证据及其界限

[最终专用验证](../../assets/verify_c010_branch_intervention_v4.py)在[独立attempt03](../../logs/c010_branch_intervention_CPU_v2_20261026/attempt03/CPU_check_v2.json)中26项通过，4.953秒。只覆盖新增路由：

| 范围 | 本轮证据 |
|---|---|
| 关闭入口 | 在资源探测、子进程及stage handshake之前拒绝，未建立运行root |
| 两组合恢复 | 用CPU张量容器实际恢复并比对参数摘要；无父模型/优化器/AD/CUDA |
| 专属身份 | 旧step/endpoint别名、组件来源交换、case_index交换均拒绝 |
| 32例与原预算 | 元数据32-case索引通过，缺一例/旧16例图总账拒绝；完整场计数51200 |
| 标签前门 | 32例退出索引及唯一nonce/PID配对检查；正常join使用显式mock，真实native出口检查拒绝该夹具 |
| 共享标签评分 | 16次合成标签返回供32条夹具指标记录使用；合成decision不能发布真实评价 |
| 四角交互 | 原W32指标作为两个明确synthetic组合输入，核对已知四角差；另核对非加性数例，未重跑原物理producer |
| 失败计数与收尾 | 第2次合成标签读取失败保存attempts2/returns1/payload unknown及已完成2条指标；实际finalizer拒绝synthetic；发布预留为64KiB |

最终attempt03含17次成功合成标签返回、34条合成指标记录（完整夹具16/32，加故障夹具1/2）；**真实GT载荷读取0**。这些不是32次真实GPU捕获、参数学习或质量收益。原进程/图/物理几何原语未重测，真实GPU恢复、32例图生命周期及实际共享评分集成仍待执行。

## 保留的实现发现和夹具失败

首次v1路由静态检查发现：扩展案例数的替换误将最终JSON发布预留从`1<<16`变为`1<<32`，会超过256MiB上限而拒绝完成发布。发现时尚未运行模型或CPU套件。[静态发现](../../logs/c010_branch_intervention_runtime_20261026/static_publication_reserve_finding_v1.json)、旧代码与关闭协议保留；另建上述v2并将正确64KiB预留加入专门检查。[旧v1禁止执行的后继提示](../../logs/c010_branch_intervention_runtime_20261026/superseded_advisory_v1.json)指向v2，没有覆盖旧绑定。

首轮新CPU验证在重复nonce负例中，通过生产exclusive JSON写入函数覆盖已有夹具，按设计被拒绝；[原脚本与发现](../../logs/c010_branch_intervention_CPU_v2_20261026/fixture_write_failure_v1.json)保留。只在后继测试夹具改用显式夹具写入，生产独占保护保持。

attempt02完成合成评分后，finalizer拒绝测试的synthetic token漏填launch_scope而产生KeyError；[原脚本与失败](../../logs/c010_branch_intervention_CPU_v2_20261026/attempt02/fixture_token_failure_v1.json)保留。该轮另有17次合成标签返回/34条夹具指标，未成为通过证据或真实质量。补齐测试token后另立attempt03，最终只计26项通过，不把前三轮相加；两项夹具问题均未导致运行器或真实标签调用。

## 当前交付和下一步

[默认v2协议](../../logs/c010_branch_intervention_runtime_v2_20261026/disabled_protocol_v2.json)四标志全false，没有scope或队列；原训练和W544质量默认也保持关闭。[实现交接v2](../../logs/c010_branch_intervention_runtime_v2_20261026/implementation_handoff_v2.json)绑定最终代码、两个原诊断参数包、CPU26项证据和上述保留记录。

旧制备方案中的“execution_not_implemented”是当时快照，不改写；本实现交接明确路由已接入，但actual_generated_cases仍为0。下一项是**一次两个组合各16例的零更新实际生成及共享自动评分**，沿原每例330秒和已冻结32例总预算；不是再次接口研究，不追加训练，不重跑已有32/544角点，也不自动重试或默认晋级。
