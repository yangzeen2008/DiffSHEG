# 嵌套导数校准与六组真实有限结果

R-2026-10-14-034 / E-302 / D-252 / C-050，2026-10-14。**新高阶诊断54/54及h/4中心差分18/18通过；六full最近点全量/KKT通过，但唯一scale1真实有限门STOP。** 42活动区有23违反，原CFM参照173行有42退化；局部pose/幅度收益不能代替原联合门。原训练policy保持，新增学习更新0。

## 新分辨率诊断与明确输入契约

同三原完整单位方向、E9/实际B1/Scott/seed144123、原RK4/50与隔离Double。新增起点及±2.5e-5共7点、5600次joint/audio/expression/gesture求值，旧±1e-4/±5e-5输出保持。新起点60帧及完整173值与归档完全相同，19点×六组=114独立SciPy/NumPy能量与原物理定义一致。提前冻结两个Richardson估计的36参考配对及18相互一致性，沿用abs1e-7/rel1e-4；全54通过，18个新普通中心差分也通过。原E30132/36与E299另外四质量尺度失败不改写。

![新嵌套层核对](../../logs/e302_nested_physical_20261014_r2/nested_resolution_validation_v1.png)

新[case输入计划](../../logs/e302_nested_physical_20261014_r2/new_projection_input_plan_v1.json)及[输入准入记录](../../logs/e302_nested_physical_20261014_r2/new_projection_input_admission_v1.json)明确以新54项诊断作为本例离线提案输入；它不回填旧门、消费旧E301投影计划或提供质量/全参数/曲率界。数值点共享且均为已见开发单位。同作者复核。

## 六full最近点真实文件与KKT

从固定保存源Adam联合位移u求六双侧条带最近点，原0.125/scale1及Adam历史1510不变。源码/六区间/求解器与计算容差均提前固定；729个活跃集合是数学求解，不是质量候选网格。完整原CFM和联合训练反向配对仍为−291.242996/−291.244976，156M位移非零；它们不被宣称为重新运行loss的全前向变化。

活跃上界为左手指、右臂、右手指、嘴颌和其他脸，左臂在条带内部。KKT互补残差6.65e-20、保存归一化primal残差2.24e-18；完整坐标另一公式最大差2.17e-19，源Adam状态保持。仅有六full参数约束，没有36块级参数梯度和整段非线性界。保存的是有符号位移，不是可晋升权重。

## 唯一实际有限点与停止

提前固定1600调用、原网络临时参数上下文和同B1/输入/seed。原参数与唯一新点各800，全部552参数/156M位移读取，无优化器step/检查点保存；源参数/buffer的对象与字节及模式/RNG恢复，起点归档输出完全相同。独立126个活动标量最大差5.55e-17；全部三参照×173=519指标配对保留，42区最终门按原幅度误差零科学容差。

| 唯一有限点对照 | 173项中的退化 | 连续性误差降低 |
|---|---:|---:|
| projected_vs_archived_CFM | 42 | 72 |
| projected_vs_archived_joint | 42 | 72 |
| projected_vs_unmoved_B1 | 84 | 39 |

| full活动组 | 一阶能量增量 | 实测有限增量 | 相对完整参考余项 | 原幅度误差门 |
|---|---:|---:|---:|---|
| left_arm | -0.015861852 | -0.011150394 | 0.0047114578 | 通过 |
| left_fingers | 1.0879104e-17 | 0.00091169063 | 0.00091169063 | 失败 |
| right_arm | 2.1319637e-18 | 0.006185442 | 0.006185442 | 失败 |
| right_fingers | 0.011110444 | 0.013945738 | 0.002835294 | 失败 |
| mouth_jaw | 2.6657374e-19 | 0.00014233627 | 0.00014233627 | 失败 |
| other_face | 2.1628291e-20 | 3.9302913e-05 | 3.9302913e-05 | 失败 |

相对CFM姿态MSE0.3923171→0.3179564、右手指幅度/GT1.239680→1.091554，仍不如起点姿态0.3077044且超过允许幅度1.062114。42相关区域中19 PASS/19 ABOVE_UPPER/4 BELOW_LOWER；五full活跃组均越界。指标与区域相互相关，不是独立样本或显著性证据。当前状态SIX_FULL_GROUP_FINITE_LOCAL_REGRESSION_STOP，固定多组候选停止，无缩步/权重/epsilon搜索。

![六组有限活动误差](../../logs/e302_six_full_finite_20261014/six_group_finite_quality_v1.png)

本例说明恢复真实条件导数并完成多组一阶最近点后，仍需处理非线性有限余项及全部质量取舍。测得余项只描述此保存位移，不作为下一点的Hessian界或步长依据。下一应提出具体有区别的非线性机制，或推进论文正式主比较与单向条件贡献实验；不再重复该候选或同例工程验收。新增论文完整[4.12及5章修订稿](../../article/thesis_draft_2026-10-14_multigroup_finite_boundary.md)，旧三冻结稿和各讨论保持，默认主稿未晋升。

## 成本及失败保存

首次v1在模型/torch加载前因准备登记代码误插入worker而NameError，实际网络调用0、Job关闭；[原失败](../../logs/e302_nested_physical_20261014/worker_setup_failure_review_v1.json)及源码/协议/stderr保持。r2仅移除worker中不应存在的准备段；其实际worker AST与已成功E299 worker除固定5600计数/结果标签外相同，科学参数/material/gates不变，[修复闭环](../../logs/e302_nested_physical_20261014_r2/setup_repair_r2.json)保存。没有重跑已完成的GPU点或覆盖失败终态。

新实际诊断父607.109秒，有限父181.172秒，共7200 joint/audio/expression/gesture求值，新VJP0；各20分钟owner预算内、CUDA allocated峰约2.418GiB，native进程/Job/Popen handle停止关闭，源状态保持。CPU求解51.812秒/峰43.40MiB，有限复核20.953秒。新增优化器/源模型更新0、累计6；未读取sealed或改变默认训练精度/推理。

证据：[r2真实协议](../../logs/e302_nested_physical_20261014_r2/protocol_v1.json)、[高阶CPU冻结计划](../../logs/e302_nested_physical_20261014_r2/CPU_review_plan_v1.json)、[高阶54审查](../../logs/e302_nested_physical_20261014_r2/author_review_v1.json)、[新投影预定计划](../../logs/e302_six_full_group_projection_20261014/offline_plan_v1.json)、[完整提案/KKT](../../logs/e302_six_full_group_projection_20261014/proposal_review_v1.json)、[有限预定协议](../../logs/e302_six_full_finite_20261014/protocol_v1.json)、[有限原生终态](../../logs/e302_six_full_finite_20261014/actual_outcome_v1.json)、[真实两输出](../../logs/e302_six_full_finite_20261014/finite_point_outputs_v1.npz)、[全指标](../../logs/e302_six_full_finite_20261014/metrics_native_v1.json)、[完整有限审查](../../logs/e302_six_full_finite_20261014/author_review_v1.json)。
