# 新四来源 cold200 真实成本与最终监督链

记录：R-2026-10-11-026；实验：E-184；决策：D-137。承接[E183 CPU准入关联](2026-10-11-final-outcome-admission-joins.md)，完成一次本地真实目标、生产停止、受限冷首窗及最终证据复核。**六个生产/复核阶段的实际最终seal和三个受限元数据区间全部通过；200次真实模型调用，零参数更新，独立原始结果复核通过。**

## 本次实测

本地 NVIDIA GeForce RTX 4070 SUPER，Torch 2.1.0+cu121、CUDA12.1、Python3.9.13。使用当前E9权重及E175的四来源输入，Wayne114、Scott104、Solomon81、Lawrence87组成一个batch；seed144123、首窗index0、float32、RK4/50、无暖场、无GT前缀及生成历史，后处理关闭。真实forward prehook索引严格为1..200；输出shape为4×34×192且有限。

| 项目 | 实际值 | 适用范围 |
|---|---:|---|
| 同步采样 | **14.6189703秒** | 146189703原始QPC ticks / 10000000Hz，包含hook与资源遥测；区间内同一I/O重试亦计入 |
| CUDA allocated峰值 | **674907648B / 643.642MiB** | 原2GiB allocated上限；reserved另为650MiB |
| worker / inner树 / outer树RSS峰值 | 1788.016 / 1814.352 / 1876.727MiB | 各自观测，不将worker值冒充整个所属树 |
| inner执行与清理 | 106.7524036 + 0.0042388秒 | 包含材料、加载、验证、采样及发布，合计106.7566424秒 |
| outer最终观测 | **116.6671739秒** | 最后原生样本包含校验与编码准备；seal自身有界写入排除 |
| 参数/持久buffer状态 | 前后完整state_dict哈希相同 | 包含参数与持久BN buffers；未单独复算逐BN统计 |
| 优化器 / 梯度 / 更新 | 无 / 无 / **0** | eval、no_grad、全参数requires_grad关闭；未执行训练梯度复核 |

[原始成本证明](../../logs/e183_final_outcome_admission_20261011/current_gpu_proofs/source_cost.json)、[worker报告](../../logs/e183_final_outcome_admission_20261011/current_gpu_proofs/source_cost_owned_v1/worker_report.json)、[独立成本分析](../../logs/e184_bounded_actual_sampling_20261011/cold_cost_analysis_v1.json)和[结果汇总](../../logs/e184_bounded_actual_sampling_20261011/actual_result_summary_v1.json)分别保留原始观测与身份绑定。本次只验证有限输出和状态，未保存/评分完整自身历史轨迹，不提供新姿态、速度、jerk、幅度、手指、表情或diversity结果。

## 停止与证据链

生产wall实际执行20008000ticks，即**2.0008000秒**，满足原2.000–2.010秒整数门；清理0.0216228秒，执行与清理合计2.0224228秒。生产RSS在0.3842003秒触发64MiB门，观测峰值117993472B，清理0.0358400秒；这是停止触发后的观测峰值，不能称内存从未越过门。两次内部worker退出码15来自预定终止；生产者正常退出0。

target、owned_stop_wall、owned_stop_rss、preprobe_review、source_cost、independent_review各自最终seal为实际PASS，fixture=false、原handle退出码0；内外Job成员均为0、remaining为空、cleanup verified。请求准备、前门复验、完整证据门复验另用实际原生QPC/STOP和65秒/1GiB/1MiB预算，未冒充生产者最终seal。

[一次性执行终态](../../logs/e184_bounded_actual_sampling_20261011/chain_terminal_v1.json)和[独立原始结果复核](../../logs/e184_bounded_actual_sampling_20261011/actual_independent_review_v1.json)关联原暂停子进程出生身份、实际exe/ppid、关键原生六API事实、原始创建inode、完整29源码和原deadline。29生产源和5038受保护历史路径前后不变，旧E179/E180拒绝、E182历史及E183已封存CPU记录未改。本轮没有新增或重跑CPU回归，349项属于E183先行控制。

共享元数据发生20次同一I/O操作重试，总等待0.1秒、最多2attempt；这是已冻结协议内的共享文件冲突处理。原任务仅一次，自动任务重试0、预算延长false。worker报告的parent_cleanup_verified=false保留发布时尚未父清理的语义；随后durable owned_capture与outer最终seal证明清理完成，不能改写旧报告字段。

原300秒TTL在准备末尾仅生成一次，现场完整证据门在其有效期内通过。归档PASS只能证明当时的执行，后续新GPU任务需要重新取得新鲜现场证据。原900秒/200calls/2GiB allocated/8GiB RSS/32MiB导出、固定清理和seal写入保留额度未改变。

## 与论文主线及下一步

本轮补上新四来源研究对照的**真实计算成本和零更新证据**：现在可以用实测而非旧机器/旧batch数值判断完整50/25质量与效率对照的执行预算。它不证明采样加速、减抖、自然度或泛化，也没有修复旧VJP数值FAIL。

[CPU容量估算](../../logs/e184_bounded_actual_sampling_20261011/capacity_planning_v1.json)按此单一冷首窗线性外推：6600调用的双种子完整50参考约482.426秒，8500调用的单计时任务约621.306秒；参考加8次计时约5452.876秒采样。均为规划，未实测后续自身历史/25步/重复，也未证明加载、哈希、遥测与清理总开销可容纳于900秒。不能直接沿用本次需在300秒原证明期限内完成复核的cold链。

现场完整证据门实际返回 `evidence_gate_passed=true`，同时明确 `execution_ready=false`、`real_backend_admitted=false`，原因是 `EXECUTOR_AND_MATERIAL_RECHECK_PENDING`。下一项先实现独立完整reference/timing执行器与材料复验，冻结新目标证据的准入及执行期限语义、原STOP/清理、逐窗持久化、真实调用计数和完整50位级重放门；CPU负控和独立入口审阅成功后才准备新鲜有界参考任务。

本轮完整reference和timing任务各0；旧训练梯度完整案例0/2，formal margin `NOT_SET`，质量 `NOT_EVALUATED`，训练 `NO-GO`。正式正文仍为88504B、SHA256 `35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a`，默认推理与封存输出保护保持。
