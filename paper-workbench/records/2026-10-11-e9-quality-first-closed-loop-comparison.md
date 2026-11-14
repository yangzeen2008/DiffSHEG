# E9完整自身历史25/50步质量与采样耗时对照

记录：R-2026-10-11-011；实验：E-169；决策：D-122。承接[真实首窗成本R010](2026-10-11-e9-single-window-cost-probe-result.md)。**完整对照已取得：50步同步采样245.042秒，25步119.639秒，约节省51.176%、比值2.048倍；主要平均质量指标变化较小，手指动态仍有增加。** 这是固定E9、两条已开放训练片、两个种子的开发结果，尚不支持正式非劣、自然度或泛化结论。

## 实际完成与证据身份

| 项目 | 本轮事实 |
|---|---|
| 条件 | Scott `2_scott_0_26_26`、Lawrence `4_lawrence_0_108_108`；seed144123/244123；RK4/50及25；float32批量2 |
| 完整支持集 | 每个条件/种子16窗，各片180唯一提交帧，即12秒/15fps；64质量窗+2暖场=66窗、4批量完整链；每步数720生成帧槽、360唯一GT帧 |
| 闭环与提交 | 各步数使用自己的上一窗 `[:,10:30]`；冷首窗无前缀，首窗提交0:30，后窗20:30；30:34前视不提交、不反馈；无GT或50步历史替代25步历史 |
| 实际调用 | hook计数9900：50正式6400、25正式3200、暖场200+100；不是心跳序号。完整50归档门在6600调用时通过，此前没有任何25调用 |
| 全50重放 | 两种子/两片/全部16窗逐字节一致，raw SHA `f9f6fdb080c25a926d57679962dd11caa1258928f7f63e47beb0e55a0707b7a3`；全部输出及逐窗/逐链记录封存 |
| 执行协议 | 新schema/目录、12输入/86源码；CPU协议SHA `a72e188d4c39fb458c1c5c0fb705902ab8e29abf9198432aeb7d814eff90cbcd`仍未就绪；现场7.641秒前门后另存就绪协议SHA `50cced513294d93dfdad08a1e7e263c58bba586a2d0d996e6ec1a09c3283635d` |
| 总墙钟及预算 | 父含加载、哈希、采样、保存和退出清理394.906秒；外层395.360秒。900秒/10000调用/2GiB CUDA allocated/8GiB父进程树RSS/32MiB导出上限均未扩 |
| 资源与退出 | CUDA allocated675140096字节、reserved698351616字节；父进程树RSS峰值1861046272字节；completed/cleanup均true；PID5480/18352独立原生确认不存在 |
| 零更新 | 编码器前后SHA均`47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`；无梯度、优化器或参数/buffer更新；无后处理 |
| 评分与独立复核 | 生产CPU评分共享入口5.047秒/RSS94318592字节；42面板、21配对、6GT控制、18种子响应完整。独立复算73470质量数值及231计时数值，最大差均0；审计4.781秒，无Torch/模型/GPU |

运行检查40/40、评分检查30/30、独立审计CPU检查18/18通过。默认入口仅校验、无Torch；未就绪执行/评分均拒绝。新900秒心跳writer独立实现短暂文件共享冲突重试，保留同一deadline、owned stop及持久错误拒绝；未修改冻结120秒探针或旧E167执行器。

根入口v1在dispatch前误用`expected_field_calls`，KeyError时runtime不存在、模型调用0。保留该入口和负回执，v2只改为协议已有字段`field_calls_expected`；实际模型dispatch一次、无模型重试。独立终态审计SHA `b6a92ef408eaf61ff2b96e43e06561eef0303c68b2005d6614362ad28cfef038`，质量报告SHA `fa5f5971b057e2f047dd8906af9543e01e91c63d1653641958bb086902860465`。

## 实测成本与联合质量

同步采样使用预计算Mel/HuBERT，包含观察hook开销；条件准备、加载、音频预处理、D2H、保存与渲染不计入采样秒数，相关执行工作仍占总900秒预算。总墙钟是两个条件共同一次任务，不能拆成各条件端到端延迟。每solver/seed只有一个有序计时，先50后25，环境顺序效应和三重复稳定性未评估。

| 种子 | 50步采样秒 | 25步采样秒 | 50/25比值 |
|---|---:|---:|---:|
| 144123 | 124.624 | 59.796 | 2.084 |
| 244123 | 120.418 | 59.843 | 2.012 |
| 两种子合计 | 245.042 | 119.639 | 2.048 |

暖场50/25分别7.703/3.781秒，单列并从上表排除。两片在同一batch，不把批时间除以2声称单片实测延迟。

下表为完整180帧pooled，百分比为`(25/50−1)×100`，没有预定非劣阈值。姿态误差使用局部SO(3)角度；speed为局部旋转增量分量RMS，jerk是该增量速度的二阶差分代理（不是协变jerk）；幅度按固定30帧锚点定义。统计先在各链内求差分，再汇总，不跨片/种子/阶段拼接导数。

| 指标 | 50步 | 25步 | 相对变化 |
|---|---:|---:|---:|
| 手臂姿态RMS误差/度 | 39.942849 | 40.021135 | +0.1960% |
| 手指姿态RMS误差/度 | 20.174220 | 20.113153 | −0.3027% |
| 嘴/颌RMSE | 0.06404846 | 0.06408457 | +0.0564% |
| 上脸其余表情RMSE | 0.14807787 | 0.14804866 | −0.0197% |
| 手臂speed RMS/度每秒 | 41.212909 | 41.367993 | +0.3763% |
| 手臂jerk代理RMS/度每秒三次方 | 19849.842 | 19917.508 | +0.3409% |
| 手臂幅度RMS/度 | 20.002065 | 19.998572 | −0.0175% |
| 手指speed RMS/度每秒 | 26.239886 | 26.553736 | +1.1961% |
| 手指jerk代理RMS/度每秒三次方 | 14538.440 | 14725.353 | +1.2856% |
| 手指幅度RMS/度 | 12.368825 | 12.474141 | +0.8515% |

手臂严格PCK由0.599826变0.601736，但RMS误差略增，两种统计不可互相替代。首30帧手指姿态误差+0.3863%，后150帧−0.4047%；后150帧嘴/颌误差+0.0661%，手指speed/jerk/幅度分别+1.2558%/+1.3166%/+0.9141%。因此不能只挑首窗或只挑有利指标。全部左右手指、51脸区域、尾部、接缝/段内jerk及分阶段数值保留在原报告。

逐片逐种子例外也保留：Lawrence/244123完整手臂姿态误差+0.9285%（后段+0.9621%），手指最大相邻转角28.7361°→29.4161°；Scott/244123手指jerk完整+2.5110%、后段+2.6539%；Lawrence/144123手指幅度完整+2.2680%、后段+2.4918%，嘴/颌后段误差+0.2486%。这些是开发样本的实际例外，不是置信界或总体最坏情况。

两种子响应中，手臂距离32.4119°→32.3174°、手指19.2082°→19.0922°、嘴/颌RMSE0.0705439→0.0705901，仍有随机响应；一个种子对不能证明总体diversity。脸原值50/25范围分别[-0.062502,0.967248]/[-0.062881,0.967878]，严格[0,1]外3648/3645坐标，约9.9346%/9.9265%；未裁剪或用诊断容差准入。

两种步数的绝对问题没有因此解决：手臂jerk/GT约2.4468/2.4551倍，接缝jerk/GT约3.8317/3.8437倍，手臂幅度/GT约0.8993/0.8991。较低jerk、较近GT尺度或较低误差各自都不能直接等于自然度。与官方模型的既有开发比较见[E166](2026-10-11-research-focus-and-quality-profiles.md)，本轮没有把E9与官方不同训练预算的比较改成正式主表。

## 与论文的关系及D-122

本轮直接补上“基于流匹配的语音驱动多模态数字人动画生成”中采样效率与联合质量的实际折衷：积分步数减半时，完整自身历史生成在这两片上采样成本约减半，姿态与表情保真变化小，手指动态有可量化增加。它是后续设计采样步数消融的实证依据，价值已超出执行器准备，但不能当作新的训练算法贡献。

D-122：25步保留为有价值的低成本开发候选，不改默认推理。下一项先在CPU冻结扩大已开放开发源片、计时重复和接缝/尾部复核的协议；源片与统计单元预先固定，避免用720生成槽或重叠窗口假装独立样本。重复任务必须另版本/另目录、如实计算新增暖场与累计实际成本，并重新检查原预算可行性。正式验证、主比较、消融、自然度和真实音频端到端效率继续开放；不读取sealed holdout，不自动长训。VJP科学FAIL/旧完整0/2及训练NO-GO保持。

本轮原990项旧路径（含旧失败、首窗实际成本与正文）SHA保持；正式论文正文、旧E167三重复29100方案与历史负终态均未覆盖。工作台本记录是开发证据，不自动入正文正式表。

## 证据与可视图

- [40/30项CPU准备与86源](../../logs/e167_solver_comparison_quality_first_v2_20261011/cpu_preparation_receipt_v1.json)、[独立18项审计检查](../../logs/e167_solver_comparison_quality_first_v2_20261011/independent_quality_review_cpu_checks_v2.json)、[现场前门](../../logs/e167_solver_comparison_quality_first_v2_20261011/target_preflight_completion_v1.json)、[执行协议](../../logs/e167_solver_comparison_quality_first_v2_20261011/execution_protocol_v2.json)、[入口前拒绝](../../logs/e167_solver_comparison_quality_first_v2_20261011/entry_pre_dispatch_rejection_v1.json)。
- [一次实际入口](../../logs/e167_solver_comparison_quality_first_v2_20261011/inference_entry_receipt_v1.json)、[父完成终态](../../bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/terminal_manifest.json)、[完整输出封印](../../bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/runtime_completion.json)、[全50重放](../../bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/milestones/replay_gate.json)、[实际逐窗计时](../../bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/timing.json)、[零更新与阶段报告](../../bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/worker_report.json)。
- [全部质量面板](../../bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/quality_first_metrics.json)、[评分发布封印](../../bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/quality_first_metrics_completion.json)、[独立实际复算](../../logs/e167_solver_comparison_quality_first_v2_20261011/independent_review_terminal_v2_verified.json)、[逐片逐种子极值与全阶段摘要](../../logs/e167_solver_comparison_quality_first_v2_20261011/verified_descriptive_summary_v1.json)。
- [耗时图PNG](../../logs/e167_solver_comparison_quality_first_v2_20261011/plots_quality_first_v2/sampling_time_full180.png) / [SVG](../../logs/e167_solver_comparison_quality_first_v2_20261011/plots_quality_first_v2/sampling_time_full180.svg)，[姿态/表情图PNG](../../logs/e167_solver_comparison_quality_first_v2_20261011/plots_quality_first_v2/pose_expression_error_full180.png) / [SVG](../../logs/e167_solver_comparison_quality_first_v2_20261011/plots_quality_first_v2/pose_expression_error_full180.svg)，[动态相对GT图PNG](../../logs/e167_solver_comparison_quality_first_v2_20261011/plots_quality_first_v2/dynamics_relative_gt_full180.png) / [SVG](../../logs/e167_solver_comparison_quality_first_v2_20261011/plots_quality_first_v2/dynamics_relative_gt_full180.svg)。
