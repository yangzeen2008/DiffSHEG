# E157：完整单例优化诊断重放与成本核验

- 记录：R-2026-09-27-014；决策：D-104；承接[E156局部实测](2026-09-27-rollout-stage0-gpu-cost-probe.md)。
- GPU执行于2026-09-27 23:42–23:59（北京时间）；本地独立复核于2026-09-28完成。记录编号沿用执行开始日期。
- 结果：**PASS_COMPLETE_SINGLE_CASE_REPLAY_ONLY**。3162项检查零失败，十项梯度摘要与45组关系通过原定比较；665个科学浮点对比中665个数值精确相同。
- 同一案例评估器耗时：旧1174.111秒，新1011.038秒，本次观测减少13.89%（1.161倍）。父进程含启动、hash、加载与保存1024.325秒，外层监督1024.524秒，均在1800秒内。
- 本轮重放已有Scott/144123/self-history，**真实不同预定案例覆盖仍3/8**；优化器更新0，未训练，GPU任务已退出。这些案例共享片段和重叠窗口，不是统计独立样本。

## 固定范围与实现

继续使用E9、完整552参数张量对应Adam、step1510、CFM评估epoch10。一窗detached warmup和四个活动窗保持完整RK4/50、batch1，禁后处理。原CFM诊断使用batch4，单次forward及两个参数VJP独立保留；八个终点分量各自求梯度，没有合并损失或优化器step。

新增[协议准备](../../assets/prepare_v5_rollout_fullcase.py)、[隔离执行器](../../assets/run_v5_rollout_fullcase.py)、[独立复核器](../../assets/verify_v5_rollout_fullcase.py)及三组回归测试。E154的68份源码、E155六份源码、E156五份运行依赖保持原hash。[协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_fullcase_v1/protocol.json)绑定九份新增/复用依赖，SHA256 `e9b2e62a2942e3f66b0a7fb2cd1e5eab9c03ae17a1628a3f7e5f460c93a1fbb0`。

单worker、单例、1800秒父进程及外层硬上限；32GiB host RSS、32GiB CUDA allocated、8GiB梯度bank上限。默认CLI只校验，显式execute才启动；失败或超时不签发完成凭据，不自动重试/扩预算。生成结果与归档逐字节一致后才保存；复核再次检查提交与实际入口历史。

## 结果保持与独立物理核验

生成40帧与旧self归档、实际入口20帧与同种子cold归档10:30均逐字节相同，最大绝对差0。十项梯度摘要、45对关系、原CFM损失、历史梯度、目标定义及支持/指标均按事前规则核验。科学浮点rtol1e-6、atol1e-8；None与零的含义保持，目标元数据和新归属路径严格校验。

保存实际entry后，独立NumPy/SciPy重算全部物理指标，共218个标量比较通过。补齐旧报告因未保存入口历史而无法重建的14个结构项：六个导数分量各full/seam共12项，预测最大相邻转角full/seam两项。MSE转RMS后使用既有rtol2e-4、atol2e-6×15^order，未在结果后放宽。旧数据预检只检查复算兼容性，不计入本次新执行结果。

旧E154没有保存原始参数梯度向量，因此本次只证明真实GPU梯度**摘要及关系**一致，不能称原始向量逐元素相同。模型、Adam、执行状态与.grad不变是worker前后观测；未独立保存整套运行状态复演。该案例仍是已开放诊断片上的工程等价检查，不是质量改进或泛化结论。

## 全程成本

| 环节 | 新版同步耗时 |
|---|---:|
| 原CFM前向与两个梯度 | 2.6361秒 |
| 普通rollout | 36.8443秒 |
| checkpoint rollout前向 | 51.2517秒 |
| 局部归属 | 3.8933秒 |
| 跨窗历史梯度 | 54.9495秒 |
| 八项终点VJP合计 | 852.4287秒 |
| 缓存范数后的45对报告 | 8.9650秒 |
| 状态核验与wrapper额外开销 | 5.7173秒 |
| 数组/报告保存及绑定 | 0.0053秒 |
| worker验证、导入及加载 | 6.2057秒 |

八次终点参数VJP占新版评估器时间84.31%，仍是主要成本：

| 分量 | 耗时 |
|---|---:|
| gesture_pose | 104.7638秒 |
| gesture_velocity | 107.3431秒 |
| gesture_acceleration | 106.5698秒 |
| gesture_jerk | 104.9404秒 |
| face_reconstruction | 108.0257秒 |
| face_velocity | 107.6722秒 |
| face_acceleration | 105.5309秒 |
| face_jerk | 107.5829秒 |

新版guard共9000calls=普通1000+checkpoint前向1000+归属0+历史600+八个终点6400；另有不进入该计数的1次batch4 CFM forward。checkpoint图内部统计8000calls，前向1000。旧同例guard10200，移除1200次局部归属重算。

host历史RSS峰值13.193GiB，CUDA allocated峰值3.277GiB、reserved峰值3.357GiB，十项梯度bank共6,241,688,960字节。计时取一次旧归档与一次新重放，不是随机交错的重复测速；不能把全部墙钟差归因于单个优化。旧pairwise未单独计时，无法单独给范数缓存的真实加速倍数。此诊断刻意保存十项梯度并做八次独立反向，其耗时不等于未来稀疏训练每步成本。

## 归档与复核

- [独立复核](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_fullcase_v1/remote_run_v1/independent_review.json)、[成本汇总](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_fullcase_v1/remote_run_v1/final_cost_summary.json)、[父进程凭据](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_fullcase_v1/remote_run_v1/run/parent_receipt.json)。
- 25条哈希链日志：加载4条、完整评估20条、保存1条；报告绑定state_verified，result/parent绑定最终artifacts_saved。
- [回传归档](../../logs/rollout_fullcase_remote_20260927/fullcase_results.tar.gz)，17文件，SHA256 `0060b74370cd8250bb9b9d0a90c38222aef504561f8caab38b619ec91304a537`。逐成员大小/hash通过；原68/新9源码、7份输入/config/statistics及E9完整hash复查通过，外层正常exit0、无timeout，GPU进程为空。
- 服务器独立目录`/root/autodl-tmp/diffsheg_e157_fullcase_20260927`；RTX4090（系统报告49140MiB），Python3.9.25、Torch2.1.0+cu121、NumPy1.26.4。原项目与检查点未覆盖。
- 40个不同CPU测试方法联合通过，42.411秒：协议16、runner12、verifier12。见[日志](../../logs/rollout_fullcase_remote_20260927/cpu_checks.log)。覆盖完整合成RK4/50、超限/超时、初始化顺序、来源/预算篡改、缺文件、停止优先和独立入口边界复算。

```powershell
.\.venv\Scripts\python.exe -m unittest tests.regression.rollout_fullcase_protocol_checks tests.regression.rollout_fullcase_runner_checks tests.regression.rollout_fullcase_verifier_checks -v
.\.venv\Scripts\python.exe assets/verify_v5_rollout_fullcase.py --protocol bvh_output/root_motion_validation/principal_v5_temporalA/rollout_fullcase_v1/protocol.json --run-dir bvh_output/root_motion_validation/principal_v5_temporalA/rollout_fullcase_v1/remote_run_v1/run --out <新的复核JSON路径>
```

## 下一步边界

本轮完整单例已完成。待补的是Scott244123self，以及Lawrence的两种子×双模式，共五例。保留旧三例与本次重复桥接，下一批完成后可称跨批次覆盖8个预定案例，不能称某一轮8/8完整执行。

[未执行的排程提案](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_fullcase_v1/remote_run_v1/next_coverage_proposal.json)：单worker串行、每例最多1800秒、聚合7200秒，44200guardcalls另5次CFM；剩余不足1800秒不开下一例，任何失败即停。7200秒并不保证五例都获得1800秒最坏时间；需下一版正式冻结，不自动启动。之后重新核验同物理帧重叠、跨种子距离与完整梯度尺度/冲突，才能讨论目标权重和有界更新实验。覆盖补齐仍不代表大规模训练、模型质量或封存确认准入。
