# E9原四片完整自身历史25/50步质量与采样成本对照

记录：R-2026-10-11-014；实验：E-172；决策：D-125。承接[冷首窗成本R013](2026-10-11-e9-batch4-cold-window-cost.md)。**原batch4的完整GPU对照、联合CPU评分和独立复核已完成。50→25步的正式同步采样合计216.612→109.110秒，节省49.6288%；合并姿态和嘴/颌误差变化较小，手指jerk增加1.1718%。25保留效率开发候选，不能写成质量改善、正式非劣或默认方案。**

## 论文问题与实际范围

本实验直接检验当前流匹配模型降低RK4积分步数后，完整连续生成的质量和采样成本如何变化。每个方案都接回自己的生成历史，评价相同物理帧；因此补上的是完整闭环的积分分辨率证据，不能由固定历史单窗或解析NFE代替。它没有训练新权重，也没有处理梯度优化支线的数值失败。

固定E9检查点、匹配统计与原条件；四条已开放train源片依次为Wayne `1_wayne_0_22_22`、Scott `2_scott_0_101_101`、Solomon `3_solomon_0_57_57`、Lawrence `4_lawrence_0_6_6`，原speaker0/1/2/3、原batch4布局。两种子144123/244123、每链16个34帧窗口、20帧自身历史/10帧提交/4帧lookahead，完整180提交帧；首窗提交30帧，后窗提交20:30，下一历史取前窗10:30。输出float32，release blend、限速和平滑全部关闭。

唯一新模型作业的顺序是：50步暖场200调用；两种子完整50步6400调用；**在6600调用处全部50输出与原归档逐字节一致后，才允许任何25步**；随后25暖场100调用及两种子完整25步3200调用。合计9900实际批量模型调用、66封印窗口、4条批次链，对应16条来源×种子×步数逻辑链。9900是实际NFE，不乘批宽4。完整50的835,584个坐标重放差异0；两个方案全部1,671,168个输出坐标与逐窗文件和自身历史一致。

## 实测成本、停止与零更新

| 观测 | 结果与口径 |
|---|---|
| 正式50/25同步采样合计 | 216.612 / 109.110秒；两种子合计，不含暖场 |
| 每条四片批次链的平均采样 | 108.306 / 54.555秒；仅一次有序观测，无CI或稳定性声明 |
| 暖场 | 50步7.047秒/200调用；25步3.422秒/100调用 |
| 父过程 / 行政入口外层 | 359.906 / 360.219秒；加载、身份验证、准备、保存、清理和完成检查均在父900秒预算内 |
| GPU内存 | allocated峰值680,584,192 B；reserved峰值700,448,768 B，分别报告 |
| 所属CPU内存 | worker RSS峰值1,625,370,624 B；进程树峰值1,988,325,376 B |
| 不变身份 | 模型及encoder前后SHA `47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`；eval、无梯度、无优化器构造，模型/优化器更新均0 |
| 退出 | leader25992、实际worker35560分别原生PID_NOT_PRESENT；额外NVIDIA查询无所属PID |
| 预算与重试 | 原900秒/10000调用/2GiB allocated/8GiB所属RSS/32MiB实际编码导出；唯一模型作业，无自动重试或预算扩展 |

同步采样使用既有Mel/HuBERT，包含观察器开销；加载、条件准备、D2H和持久化在采样计时外、父预算内。没有原始音频特征提取或端到端延迟实测；50先于25的顺序和机器状态效应尚未控制。不能把49.63%写成普适部署提速或把单次运行看作900秒上界证明。R013约495秒规划由本次359.906秒实测补充，原假设记录保持。

## 全部来源的联合质量结果

以下为完整180帧、两种子合并的25相对50变化，百分比以50为分母；误差下降和活动强度下降必须分别解释。

| 指标 | 50步 | 25步 | 变化 |
|---|---:|---:|---:|
| 手臂SO(3)姿态RMS，deg | 30.956501 | 30.967595 | +0.0358% |
| 手指SO(3)姿态RMS，deg | 17.001417 | 16.990111 | −0.0665% |
| 嘴/颌原系数RMSE | 0.08546215 | 0.08546537 | +0.0038% |
| 手臂速度RMS，deg/s | 37.411566 | 37.427302 | +0.0421% |
| 手臂jerk代理RMS，deg/s³ | 18095.908531 | 18103.174541 | +0.0402% |
| 手臂局部幅度RMS，deg | 18.265491 | 18.268377 | +0.0158% |
| 手指速度RMS，deg/s | 23.693148 | 23.885524 | +0.8119% |
| 手指jerk代理RMS，deg/s³ | 13739.416443 | 13900.417136 | +1.1718% |
| 手指局部幅度RMS，deg | 9.558318 | 9.551456 | −0.0718% |

手指匹配GT的jerk误差也增加0.7957%。这里的手势jerk是局部SO(3)旋转增量速度的二阶差分代理，不是协变物理jerk；脸使用未裁剪原系数的三阶差分。速度、幅度、左右手指、51脸区域、原值越界、双种子响应全部保留，不能只用较低jerk或合并姿态分数准入。

| 来源，两种子合并 | 手臂姿态 | 手指姿态 | 嘴/颌误差 | 手指jerk |
|---|---:|---:|---:|---:|
| Wayne | −0.2153% | +0.1468% | −0.0285% | +2.3996% |
| Scott | −0.0121% | −0.1158% | −0.1255% | +2.8169% |
| Solomon | +0.3003% | −0.0348% | +0.1771% | +0.9631% |
| Lawrence | −0.0350% | −0.1426% | +0.2215% | +0.3242% |

不以平均值隐藏例外：Solomon种子244123后150帧手臂姿态+1.0448%、嘴/颌误差+0.5256%；Wayne种子144123后150帧手指jerk+3.4154%。Solomon种子144123后150帧手指幅度−2.8153%，另一种子同段+1.7254%。首30、后150和完整180的导数支持分别计算，后段不包含跨入首段的边或stencil，三个阶段不能作为独立重复样本。

评分包含90质量面板、45配对变化、12 GT身份控制、30双种子响应。来源、单种子、双种子合并及每种子跨来源统计均保留；每方案1440生成帧槽对应720独特GT帧，独立来源数4，两个种子嵌套于来源。双种子距离是描述性响应，不是总体多样性或泛化估计。

## 接缝及段内问题仍存在

每180帧链有15个提交边界，177个四帧stencil中45个跨边界、132个段内；先在各自链内求导，再池化平方能量，跨链stencil为0。完成240边界案例、16链、120配对边界、48排名，以及来源/种子/整体汇总。

| 合并手臂jerk诊断 | 50步 | 25步 | GT参照 |
|---|---:|---:|---:|
| 接缝平方能量份额 | 40.8599% | 40.7443% | 24.6902% |
| 接缝RMS / 同位置GT | 2.7534 | 2.7506 | 1 |
| 段内RMS / 同位置GT | 1.8967 | 1.8993 | 1 |

手指接缝/段内RMS相对GT从1.9331/1.2780变为1.9472/1.2960。较低步数没有修复既有动态问题；接缝富集和段内过强同时存在。这是位置描述，不能证明硬拼接是根因、积分步数造成所有抖动或自然度已改善。

## 验证、失败保留与D-125

新生产契约47、执行器65、评分器32项CPU检查通过；交叉审阅11组含13项身份/资源负控。独立graph39行政负控、13 raw数组负控和实际377绑定前后SHA通过，先验完整终态、原生退出、101源码、8现场材料及全部输入后才读取实际预测。独立数值复算156,025质量、132,637接缝、231计时标量通过；质量/计时绝对差0，接缝按原相对1e-10/绝对1e-9门通过，未放宽输出重放或数值门。另13独立数学控制及3流式哈希控制通过。

开发中修正了batch2旧测试夹具的提交函数和监督回执适配，并补缺失os导入；早轮工具输出没有独立raw日志，另存明确为摘要的失败说明。执行器63项首轮通过后，交叉审阅发现最后pending清理需要900秒末次检查，以及两种cleanup拼写都应拒绝显式矛盾；保留v1/v2回执，最终v3的65项覆盖两项修正。评分发布移到独立sibling目录，保持运行封印的精确inventory不变；旧31项回执保留，最终32项验证发布不会改运行文件。独立数学准备v1的78面板假设由v2补全新增种子池化90面板/整体接缝；公式和容差不改。流式哈希v2控制的Path子类覆盖会被路径转换丢弃，原回执保留，第三项不能证明禁止整文件读取；新增v3全局禁用read_bytes并实测10次1MiB读取请求（9块数据及EOF），三项有效控制通过。此修正仅涉及CPU测试夹具，已封存的驱动、数学复核和实际模型结果均不改。实际模型只执行一次。

论文说明图v1的下排标签与脚注重叠，原图及封印保留；独立v2仅修版面，不改变数据、评分或重跑模型。图为开发说明，不入正式正文。

**D-125：四来源完整闭环实测支持继续保留25步作为效率开发候选；不晋升默认或宣称质量非劣。下一项仅CPU核对E169已有原batch2两片与E172新原batch4四片的共同统计口径，保留批宽/计时分层后汇总六条开放来源，并提出新来源、重复计时与顺序控制的前瞻方案。** 不能把旧两片加新四片说成本轮新六片GPU执行，也不自动补第二个模型作业。正式非劣、自然度、泛化、原始音频端到端效率继续开放。VJP科学FAIL/完整0/2、训练NO-GO和sealed/reserved保护保持；正式正文未改。

## 可复核证据

- [新CPU契约](../../assets/e9_batch4_quality_first_contract_v1.py)、[完整执行器](../../assets/run_e9_batch4_quality_first_v1.py)、[联合评分器](../../assets/analyze_e9_batch4_quality_first_v1.py)、[CPU准备协议](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/protocol.json)、[单独就绪协议](../../logs/e172_batch4_quality_first_20261011/execution_protocol_v1.json)。
- [契约47项](../../logs/e172_batch4_quality_first_20261011/contract_cpu_controls_receipt_v1.json)、[执行器65项最终v3](../../logs/e172_batch4_quality_first_20261011/runtime_cpu_controls_receipt_v3.json)、[评分32项](../../logs/e172_batch4_quality_first_20261011/metrics_cpu_controls_receipt_v2.json)、[独立交叉审阅](../../logs/e172_batch4_quality_first_20261011/peer_runtime_contract_review_receipt_v1.json)、[默认CLI无执行](../../logs/e172_batch4_quality_first_20261011/default_cli_validation_receipt_v1.json)、[早期夹具失败摘要](../../logs/e172_batch4_quality_first_20261011/development_failure_note_v1.json)。
- [唯一GPU入口](../../logs/e172_batch4_quality_first_20261011/inference_entry_receipt_v1.json)、[父完成封印](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/runtime/runtime_completion.json)、[逐窗50门](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/runtime/milestones/replay_gate.json)、[资源与阶段](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/runtime/worker_report.json)、[监督清理](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/runtime/supervisor_receipt.json)、[原生/NVIDIA额外退出](../../logs/e172_batch4_quality_first_20261011/root_native_gpu_cleanup_receipt_v1.json)。
- [联合质量与接缝完整报告](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/metrics_cpu_v1/batch4_quality_first_metrics.json)、[评分封印](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/metrics_cpu_v1/batch4_quality_first_metrics_completion.json)、[377绑定实际独立graph](../../logs/e172_batch4_quality_first_20261011/independent_batch4_full_graph_review_receipt_v1.json)、[288893质量/接缝/计时标量独立复算](../../logs/e172_batch4_quality_first_20261011/independent_joint_scalar_review_receipt_v1.json)、[实际数字与全部例外摘要](../../logs/e172_batch4_quality_first_20261011/actual_result_summary_v1.json)。
- [独立39门控](../../logs/e172_batch4_quality_first_20261011/independent_batch4_full_graph_controls_v1.json)、[独立13 raw控制](../../logs/e172_batch4_quality_first_20261011/independent_batch4_full_raw_controls_v1.json)、[13数学控制](../../logs/e172_batch4_quality_first_20261011/independent_math_controls_receipt_v1.json)、[3流式哈希控制最终v3](../../logs/e172_batch4_quality_first_20261011/independent_driver_v3_controls_receipt.json)、[3211项历史保护基线](../../logs/e172_batch4_quality_first_20261011/preservation_baseline_v1.json)。
- [四面板开发说明图PNG](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/figures_cpu_v2/quality_efficiency_overview_v2.png)、[同画布矢量PDF](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/figures_cpu_v2/quality_efficiency_overview_v2.pdf)、[图表数字](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/figures_cpu_v2/plot_data_v2.json)、[图来源封印](../../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/figures_cpu_v2/figures_completion_v2.json)、[实际PNG视觉检查](../../logs/e172_batch4_quality_first_20261011/figures_visual_review_v2.json)。PDF由同Matplotlib画布导出，未另行渲染核验。
