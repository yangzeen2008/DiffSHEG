# E156：局部归属检查的真实GPU成本对照

- 记录：R-2026-09-27-013；决策：D-103；承接[E155实现与CPU等价检查](2026-09-27-rollout-stage0-optimization.md)。
- 结论：**`PASS_LOCAL_OWNERSHIP_COST_PROBE_ONLY`**。同一真实生成图上，旧局部归属检查计算耗时111.2905秒，新版两次为4.0525/3.9695秒，额外网络调用1200→0。
- 121项独立核验通过，82,944个实际局部Jacobian元素精确符合期望mask；提交结果和入口历史对归档参考的最大差均为0。
- 本轮优化器更新0，GPU任务已退出、SSH连接已关闭。它不包含十项参数梯度诊断，真实阶段0覆盖仍为3/8。

## 本轮执行范围和实现

固定已有Scott / seed144123 / self-history，使用原E9及552个参数张量对应的完整Adam状态、step1510。先构建一次完整RK4/50轨迹：一窗detached warmup加四个活动窗，1000次field调用；在同一保留图上依次测新版、旧版、新版归属检查。旧版四片分别触发600/400/200/0次重算，两次新版均为0。另存局部梯度矩阵的直接反向观测单列计时，额外field调用亦为0。

新增三份执行组件及相应测试，没有替换E154原68份源码或E155六份源码：

- [准备与固定协议校验](../../assets/prepare_v5_rollout_cost_probe.py)：绑定原协议/输入/检查点、新源码、既有self与cold参考数组及归档清单；重新计算摘要也不能放宽案例、600秒/2200次上限或打开训练。
- [有界执行器](../../assets/run_v5_rollout_cost_probe.py)：默认仅验证，显式执行才派生一个worker；父进程硬停止覆盖worker启动、完整hash、加载、计算与保存。第2201次调用会在模型执行前被拒绝，结果只有在状态核验和数组保存成功后才写出。
- [独立复核器](../../assets/verify_v5_rollout_cost_probe.py)：NumPy重建并逐元素比较实际局部Jacobian，检查提交/历史、原归档引用、阶段哈希链、时间与调用分解、父进程正常结束及无停止记录；不加载研究模型。

最终[协议v2](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v2/protocol.json) SHA256：`53c4b687ad4e5fe4e49ccb65049563f8da7a69fce28a147cc3a6488f2c36c8c5`。单进程、batch1、完整50步、32GiB host RSS、32GiB CUDA allocation及原8GiB梯度存储上限保持；没有CFM、八项终点参数VJP、普通前向重复或history probe。

## 首次启动失败及修正记录

首次执行在模型加载/网络调用前失败：`reset_peak_memory_stats`在CUDA allocator尚未初始化时返回`Invalid device argument 0: did you call init?`。父进程4.853秒、外层监督5.071秒后以exit1结束，阶段记录调用数全为0；没有生成或更新研究权重。

PyTorch 2.1本地源码核验确认`is_available()`不足以初始化该allocator。修复仅在统计重置前显式调用`torch.cuda.init()`及`torch.cuda.set_device(device)`，仍在模型状态加载之前；采样、检查内容、容差与资源协议未变。[修订差分与身份核验](../../logs/rollout_cost_probe_remote_20260927/init_fix_revision_audit.json)确认新旧协议仅runner源码摘要不同，E155六份源码保持。

失败的[协议v1](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v1/protocol.json)、[停止记录](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v1/remote_failed_v1/run/stopped.json)、[14文件归档](../../logs/rollout_cost_probe_remote_20260927/cost_probe_failed_v1_results.tar.gz)全部保留。v1依赖的修复前源码保存在[原110文件传输包](../../logs/rollout_cost_probe_remote_20260927/cost_probe_transfer.tar.gz)，不能拿当前修复后源码冒充该次执行版本。

修正版重新冻结、重新校验，在原隔离目录下新建`fix1`目录运行。除内部600秒界限外，增加外层590秒硬上限；外层只管理自己建立的进程组，无自动重试循环。首轮5.071秒加修正版187.794秒，**累计执行192.865秒**；首次启动至修正版完成的自然墙钟为485.243秒，均在600秒内。前期本地开发、测试、预检及后续归档时间不属于模型执行耗时。

## 实测结果

| 环节 | 同步计时 | 新增field calls |
|---|---:|---:|
| 完整checkpoint前向，含warmup | 51.6262秒 | 1000 |
| 新版归属检查，旧版之前 | 4.0525秒 | 0 |
| 旧版四块检查的计算时间之和 | 111.2905秒 | 1200 |
| 新版归属检查，旧版之后 | 3.9695秒 | 0 |
| 实际局部梯度数组留存 | 3.8981秒 | 0 |

旧版整段loop为111.2937秒，包含逐块日志、RSS读取及小数组复制；上表比较使用四块同步计算计时之和。两次新版来自同一案例、同一图，不能当成两个独立样本，也不以它们推断完整诊断或训练的加速倍数。

修正版worker约186.685秒，执行器父进程187.616秒，外层监督187.794秒，均包含各自范围内的初始化、核验与保存。主机进程历史RSS峰值5.058GiB，CUDA分配峰值3.169GiB、保留峰值3.221GiB。这次不存十项参数梯度bank，不能用这些峰值替代完整诊断的资源需求。

模型、buffer、完整Adam、模式、随机状态与`.grad`前后hash保持。提交数组与原self-history归档逐元素相同，实际入口20帧与同种子cold归档10:30逐元素相同；局部原/新梯度mask和actual-piece路由共82,944元素独立精确检查通过。状态hash仍是worker观测，未独立重放完整权重、Adam或参数梯度。

## 回传和验证入口

- [独立复核：121项、0失败](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v2/remote_run_v1/independent_review.json)。
- [计时、资源、两轮预算和范围汇总](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v2/remote_run_v1/final_cost_summary.json)。
- [真实worker报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v2/remote_run_v1/run/result.json)及[父进程收据](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v2/remote_run_v1/run/parent_receipt.json)。
- [17文件回传归档](../../logs/rollout_cost_probe_remote_20260927/cost_probe_fix1_results.tar.gz)，56153字节，SHA256 `d359ea68db91ef093f523d25a4008bfc8f240a27070b5a95cb4e31d04c302e7f`；[归档与逐成员验证](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v2/remote_run_v1/local_archive_verification.json)通过。
- [远端结束后身份清单](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v2/remote_run_v1/results_manifest.json)：原68份源码、新5份运行依赖、7份原输入/config/统计及E9完整SHA保持，GPU进程为空。E9 SHA仍为`7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9`。

环境为RTX4090（系统报告49140MiB）、Python3.9.25、Torch2.1.0+cu121、NumPy1.26.4。独立远端目录为`/root/autodl-tmp/diffsheg_e156_probe_20260927/fix1`；原项目和检查点未覆盖。

37个不同CPU测试方法通过：协议13、执行器12、复核器12。最初三组36项联合19.964秒通过，启动修复新增1项0.049秒通过；修复后执行器12项亦整体通过（11.433秒）。没有把重复测试或单测中的子组合累计成新增方法。

```powershell
.\.venv\Scripts\python.exe -m unittest tests.regression.rollout_cost_probe_protocol_checks tests.regression.rollout_cost_probe_runner_checks tests.regression.rollout_cost_probe_verifier_checks -v

.\.venv\Scripts\python.exe assets/verify_v5_rollout_cost_probe.py --protocol bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v2/protocol.json --run-directory bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v2/remote_run_v1/run
```

测试包括启动顺序、超时、额外调用、状态改变、错误参考、缺失/截断/写入失败、路径越界，以及重新封装hash但保持标量L1的错误梯度位置。日志见[初次联合回归](../../logs/rollout_cost_probe_remote_20260927/cpu_regression.log)和[CUDA启动回归](../../logs/rollout_cost_probe_remote_20260927/cuda_initialization_regression.log)。

## 决策和下一步

E155的局部归属优化现在有真实CUDA证据，可以进入完整单例诊断评估。下一项把已有优化案例评估器接入隔离执行入口，在预冻结预算下完整重放已有self-history一例，核对十项梯度摘要、45组关系及完整指标，并单独测量八次参数VJP、缓存范数/点积和端到端时间，再决定如何补齐剩余覆盖。

本次没有测缓存范数的真实收益，没有执行原CFM或八项终点参数梯度，未证明完整8例能在一小时完成，更不能把111→4秒当训练加速。完整阶段0仍3/8；没有选择新训练权重/频率、启动批量训练、晋升默认或读取封存数据。
