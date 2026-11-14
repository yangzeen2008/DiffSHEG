# R-2026-09-27-011：完整滚动终点阶段0远程执行

关联E-154 / D-101，承接[冻结准备](2026-09-27-rollout-stage0-preparation.md)。用户确认GPU ready后开始推进，沿用先前“先不要训练”的边界，本轮只执行冻结的零更新阶段0。

最终状态：**STAGE0_WALL_CAP_STOPPED_INCOMPLETE，完成3/8；已完成部分独立复核0失败，整体仍未完成。** 父进程在3600秒上限终止worker，优化器更新0；GPU进程已退出，SSH连接已关闭。没有启动批量训练、生成候选权重或读取封存输出。

三例均来自Scott，Lawrence尚未覆盖。已保存案例的完整RK4/50普通与可微输出一致、生成历史梯度有效，但不能因此选择新损失权重或宣称训练质量通过。本轮确认的主要限制是诊断计算成本；一次诊断包含8次独立终点反向，不能把约20分钟/例当作一次加权训练更新的耗时。

| 完成案例 | 单例总耗时 | 普通采样 | checkpoint前向 | 普通/可微最大差 |
|---|---:|---:|---:|---:|
| Scott / 144123 / cold_start | 1216.644s | 31.751s | 47.300s | 0 |
| Scott / 144123 / self_history | 1174.111s | 40.090s | 56.187s | 0 |
| Scott / 244123 / cold_start | 1150.258s | 31.979s | 47.352s | 0 |

第四例Scott/244123/self_history已开始，但在限时停止前没有完整产物，不计入完成数。四个Lawrence案例未执行。详见[最终独立复核](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_run_v1/independent_review.json)：2579项检查、660项独立数值比较、0失败，状态仍为`INCOMPLETE_NOT_VERIFIED`。

预检：单卡RTX4090，总显存49140MiB、可用48509MiB，启动前无GPU计算任务或安装/训练进程；数据盘可用约243.54GiB。Python3.9.25、Torch2.1.0+cu121、NumPy1.26.4、SciPy1.13.1及真实训练器依赖导入通过。E9完整SHA256与冻结起点一致。

独立运行目录为`/root/autodl-tmp/diffsheg_e154_stage0_20260927`。78文件传输包校验后解压，E9只链接到E140隔离目录中保留的原始文件；全部68个源码、最小输入、config/statistics和协议默认验证通过，未覆盖原项目。协议SHA256保持`646343905eaf343b20d3934925417fdcb1ed3f071da01cd5c48e2cd8bc6f2309`。

监督器PID2011于Unix时间1790510337.632826启动，仅运行`assets/run_v5_rollout_stage0.py --execute`的冻结8例：两片、两种子、冷启动及自身历史；完整RK4/50，10分量分别求梯度。既有执行器父进程3600秒看门狗及32GiB CUDA、32GiB RSS、8GiB CPU梯度存储边界保持。成功、错误或超限均保存终态，不自动缩例/缩步重跑。

本地连接、预检、部署、启动和状态回执保存在`logs/rollout_stage0_remote_20260927/`。登录口令只保留在连接进程内存，没有写入脚本或记录。监督进程从Unix 1790510337.6699295至1790513940.1160064，间隔3602.446秒（含启动/退出开销）；worker由既定3600秒看门狗终止，exit code为2。

最终[18文件归档](../../logs/rollout_stage0_remote_20260927/stage0_results.tar.gz)为164707字节、SHA256 `5835b4791084f21f970aa8f1e4f59178cf389d2a8d44174f3a711d9244857191`；[本地归档与逐成员校验](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_run_v1/local_archive_verification.json)通过。[服务器结束后身份清单](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_run_v1/results_manifest.json)确认68份冻结源码、7份绑定输入/config/statistics及原E9完整哈希未变，GPU计算进程为空。最终停止记录保存在[watchdog_stop.json](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_run_v1/run/watchdog_stop.json)。

[43次监测回执摘要](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_run_v1/monitor_summary.json)中，采样GPU总占用最大5369MiB（约5.24GiB），观测到的worker VmHWM最大14739914752字节（约13.73GiB）。前者是`nvidia-smi`采样值，不能冒充真实PyTorch分配峰值；后者是停止前观测到的OS高水位。本次停止原因是时间上限，未出现OOM或数值异常。未完成第四例没有最终内存状态哈希；前三例状态保持检查通过，磁盘原始权重保持。

复核器另有10项CPU合成正负控制通过（6.905秒），包含与PyTorch目标计算对照及辅助指标篡改拒绝；未重跑全仓库测试。独立复核覆盖可重建的物理指标和报告一致性；未保存的参数梯度向量、完整状态载荷及self入口历史仍是明确限制。

## 第一例及诊断成本

Scott/144123/cold_start于总运行约1231秒时完成并进入自身历史分支。首例本身耗时1216.644秒：原CFM及两次梯度3.345秒、普通四窗采样31.751秒、checkpoint四窗前向47.300秒、结构探针与8次分量梯度1113.629秒。八次分量梯度分别耗时114.57–121.67秒，合计938.962秒；一次诊断耗时不能当作加权loss的一次训练更新成本。

首例[归档校验](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_snapshot_1/local_archive_verification.json)确认传输包与两个成员SHA一致。[增强独立复核](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_snapshot_1/independent_review_v2.json)重算8分量的full/seam/interior及子组，并补幅度、面部范围与最大相邻角，928项检查（含250项数值对照）0失败；整体仍为`INCOMPLETE_NOT_VERIFIED`（1/8）。普通与checkpoint输出最大差0；三个历史梯度L1约1.551/1.890/2.080；该例内部模型/Adam及模式/RNG保持检查通过。参数梯度向量和前后完整状态未写盘，因此状态/梯度只能核对报告一致性，不能声称独立重放。

[梯度摘要](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_snapshot_1/first_case_summary_v2.json)显示主CFM范数2861.105，原总损失与其cosine为0.99729。手势与面部jerk的未加权范数分别为CFM的3392.749倍和3827.511倍；手势速度对CFM的cosine为-0.03156，其余终点全局cosine也接近0。这些分量物理量纲不同，不能据单例比例直接相加或选权重，也不能把轻微负向称为强冲突。

三阶导MSE含物理时间尺度`15^6=11390625`，所有已完成梯度均有限，百万级原始范数不是已发生数值爆炸的证据。首例梯度CPU存储6,241,688,960字节（约5.81GiB），低于8GiB界限。[梯度Gram矩阵审查](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_snapshot_1/gradient_gram_consistency.json)确认全局及各模块归一化矩阵半正定，仅证明报告自洽；未据此扫描或选择损失权重。

同时完成[独立CPU合成成本拆分](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_cost_audit_v1/cpu_synthetic_counts.json)：cold/self含普通对照及所有重算分别9800/10200次field调用（另有一次batch4的CFM前向）；local提交探针额外触发1200次重算，8分量独立反向触发6400次重算。合成调用计数解释执行结构，不是服务器耗时预测；本轮运行未按分析结果中途改变协议。

[后续成本候选方案](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_cost_audit_v1/prospective_cost_plan.md)区分已合成验证的两段式归属检查/范数缓存与尚未通过的batched VJP。后者在极简合成模型中一致，但缩小随机UniDiffuser的CPU单次前向上，按预设容差仅6/8梯度通过；两个jerk未通过，并有None/连通零梯度语义缺口。未放宽容差、未加载研究权重、未据此替换服务器执行器。

## 双历史核验与评分范围

Scott/144123/self_history耗时1174.111秒，普通含暖机前向40.090秒、checkpoint含暖机前向56.187秒；报告模型/Adam及模式/RNG保持，普通与可微输出最大差0，后三窗至前三窗历史梯度L1约2.359/2.481/2.387。

[第二快照独立复核](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_snapshot_2/independent_review.json)覆盖1658项检查、410项独立数值比较，0失败，仍为`INCOMPLETE_NOT_VERIFIED`。同物理帧`cold[30:60]`与`self[0:30]`逐元素完全相同。self的全部零阶项、导数段内、幅度/面部范围及可重建最大相邻角一致；12个导数full/seam组合及2个预测max-angle full/seam区域因入口生成历史未保存，不能独立复算。未用另一路的历史冒充原始保存证据。

[双模式摘要](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_snapshot_2/two_case_summary.json)中，self主CFM范数2894.68、原总3189.26、两者cosine0.997568；手势与面部jerk范数约1.2141e7/9.4571e6，依然需区分物理量纲。这是同一片/同一种子的重叠单位，不能当成两个独立样本。

评分范围差异足以改变全段幅度摘要：cold手势幅度/GT为1.3481，self为0.6947，而共同30帧输出完全相同；self新增源帧`[160:170]`手势幅度比0.3961、右手指0.1183。self全段左/右手指比分别2.4755/0.3805。上述值已独立复算，只说明局部活动及部位失配，不能宣称历史模式改善/退化或质量准入通过。

## 第三例及有限双种子证据

[最终三例摘要](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/remote_run_v1/final_case_summary.json)记录Scott/244123/cold_start的主CFM范数2496.95、原总2683.37、两者cosine0.996135；手势速度对CFM cosine变为+0.05430，而前两例为-0.03156/-0.00862，因此没有稳定负向冲突结论。完整三例耗时合计3541.013秒，rollout field共29800次；这不含CFM前向和被中止第四例，不能当作整轮总调用数。

仅Scott冷启动有完整双种子输出，可独立计算手势RMS距离0.359525 rad、面部RMS距离0.127873。完整`result.json`未产生，因此没有服务器终态配对报告可作数值一致性比较；其余三组双种子未覆盖。非零距离不构成多样性质量、稳定性或泛化结论。

下一步是诊断执行方式与预算的收敛：低风险候选包括两段式实际图归属检查、缓存范数和阶段进度；并发独立案例需统一deadline及聚合内存/梯度bank/CUDA守卫。当前单例约5.81GiB梯度bank，两个bank已超过原8GiB额度，不能把原预算复制到多个进程。部分静态条件可复用，但不能缓存依赖时间步的完整音频分支。上述候选尚未形成获准的新服务器执行协议；本轮不自动扩时、重试或开始训练。
