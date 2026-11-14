# E9原batch4冷首窗重放与成本实测

记录：R-2026-10-11-013；实验：E-171；决策：D-124。承接[六片输入与接缝定位R012](2026-10-11-e9-seam-localization-and-open-source-expansion.md)。**原四片布局的一次GPU冷首窗已完成：200次实际批量调用，同步采样7.891秒，父过程29.781秒；全部26,112个坐标与原归档逐字节一致，模型状态不变、零更新，独立核验两个所属PID已退出。** 该结果补齐扩大连续生成对照前的批宽成本证据；六片的新25步质量及新完整50步重放仍未执行。

## 实际范围与结果

固定E9检查点及encoder身份，保持E148原batch4顺序：Wayne `1_wayne_0_22_22`、Scott `2_scott_0_101_101`、Solomon `3_solomon_0_57_57`、Lawrence `4_lawrence_0_6_6`，speaker依次0/1/2/3。仅seed144123、window0、RK4/50、float32[4,34,192]；无前缀、无历史、无暖场，执行一次。release blend、限速、平滑均关闭。200NFE为200次四片批量模型调用，不换算为800次模型调用。

新契约先验证E170全部六片条件与两种子归档，再提取原四片，和E148原输入/归档逐成员位级比较。继承的旧batch2后端仅提供固定模型、配置及现场身份；其旧重放结论不用于这次四片验证。新实际独立审计核验67项输入绑定：6包成员、37来源、4旧seed来源、12模型/配置/统计输入、8新现场材料；另核验固定旧桥接协议和88份源码。

| 观测 | 实际结果 |
|---|---|
| 调用与输出 | 200次完成调用，1个完整封印窗；4×34×192＝26,112坐标，位级差异0 |
| 同步采样 | 7.891秒；条件准备/seed/初次同步在计时前，末次同步在计时内 |
| 父过程及外层 | 父29.781秒，包括加载、验证、采样、保存、清理和终态发布；行政入口外层30.078秒 |
| GPU内存 | CUDA allocated峰值680,584,192 B，reserved峰值700,448,768 B；前者受2GiB上限约束，后者单列 |
| CPU内存 | 工作进程RSS峰值1,610,203,136 B；所属进程树峰值1,886,539,776 B，原8GiB停止门内 |
| 状态与退出 | encoder前后SHA相同；eval、无梯度、无优化器构造/更新；leader24320及worker15192原生PID_NOT_PRESENT |
| 资源及重试 | 原120秒/200调用/2GiB allocated/8GiB所属RSS/32MiB导出门；唯一模型作业，无自动模型重试或预算扩展 |
| CPU与独立检查 | 契约32/32、执行器91/91；独立10项数值/边界、9项终态、23项源码审查及新增10项停止证明schema控制均通过 |

采样计时包含首采样内核和观测开销，使用既有Mel/HuBERT；不包含原始音频特征提取，不是端到端部署耗时。条件准备、D2H、保存、模型哈希和文件身份验证分别计时，全部仍在120秒父预算内。报告中D2H为0秒表示当前时钟分辨率下未分辨，不能解释为无成本。

父终态SHA `8ed63022247f2788a738b9a1d4eea30fa6acee571409f77fbf120505a2a3152a`；新执行协议SHA `f0544e19d6c242e0e5eaba7edbefe2defe5cf98559d261c3fd382429feaef1ff`。原四片归档首窗raw SHA `22a09f4aa982c1cb300f812d0f2d688a9c0c4d26356bbb8345008fc0e3789935`，实际相同。独立v2回执SHA `1c4338b6159a2dd0b9f1e927d3e7bf2eb81800c7bc31138aa725167691c0c9d2`，在原生退出与输入封印检查后复核完成数组，没有放宽容差。

## 验证中发现的问题及版本保留

生产CPU检查发现六片NPZ解包大小超过4MiB；新契约只把该输入归档读取护栏改为8MiB，原四片归档仍4MiB，实际GPU/导出预算不改。独立源码审查发现Windows虚拟环境启动器leader与实际Python worker可能不同，完成回执应匹配supervisor.telemetry_pid，并仍验证leader身份及全树退出。最终91项检查包含两PID不同的合法案例与缺失/错配拒绝。

独立源审查v1曾把合法SHAPE位置参数误按关键字检查，拒绝记录保留；修正的是新独立AST检查。实际独立终态v1又因将停止证明的四字段对象直接等同于三字段文件绑定而在读取实际数组前拒绝。v2严格核验status并比较path/bytes/SHA投影，新增10项合法与漂移负控后完成实际审计。原生产源码、协议、GPU输出和容差均不改，不重跑模型。

行政CPU脚本还分别遇到仓库导入路径及相对路径绑定错误，在协议写入/模型派发、规划回执写入之前退出；原v1及结构化失败记录保留，新v2分别补路径。初次契约失败日志为会话工具输出转存，回执明确换行/缩进规范化及源绑定限制。执行器首轮86项检查只遇到未就绪拒绝异常的测试期待类型错误，改正测试期待后最终91项通过；首轮工具输出未单独封印，另存明确标为代理报告转述的说明，不冒称完整原始日志。上述CPU修正不能称为GPU重试。本轮实际模型作业只有一次。

## 成本规划与D-124

从实际冷首窗7.891秒/200调用出发，假设未来各窗及50/25步每次批量调用成本相同，并只保留一次本次非采样开销21.890秒，则原batch4完整对照9900调用（正式9600＋暖场300）的线性规划为390.6045＋21.890＝412.4945秒；对整个估算加20%敏感性得到494.9934秒，算术上低于原900秒。**这些是假设规划，不是完整链实测、置信区间、稳定计时或900秒上界保证。** 历史长度、冷/热内核、顺序和机器状态都可能改变成本。

未来保留原4+2布局，两个作业各9900调用、总19800，分别遵守900秒/10000调用/2GiB allocated/8GiB所属RSS/32MiB实际导出；不能合成一个19800调用作业或从批宽4点估计替代batch2实测。原三重复估算越界与顺序效应缺口继续保留。

D-124：本轮实测支持继续准备原batch4的完整自身历史25/50步开发对照。下一项另做完整链执行/评分版本，固定两种子、16窗/180提交帧，每条使用自身历史，完整50归档位级门全部通过后才开始任何25；保留逐窗封印、联合pose/speed/jerk/amplitude/fingers/expression/diversity及接缝/段内证据。当前冷窗入口只接受window0与50步，不能直接扩为900秒运行。

这一步的论文用途是让四位说话人的低步数质量/成本比较具有真实可执行的预算依据；尚未证明25步在新增四片上的保真、动态或自然度。E169两片开发结果及E170接缝/段内问题保持，25仅为候选；正式非劣、泛化、自然度、计时重复、顺序控制和原始音频端到端效率继续开放。VJP科学FAIL/完整0/2及训练NO-GO保持，不自动长训、读取sealed/reserved输出或修改默认/正式正文。

## 可复核证据

- [新契约源码](../../assets/e9_batch4_cost_probe_contract_v1.py)、[只读执行器](../../assets/run_e9_batch4_cost_probe_v1.py)、[CPU准备协议](../../bvh_output/official_diffsheg/e9_batch4_cost_probe_v1/protocol.json)、[独立执行就绪协议](../../logs/e171_batch4_cost_probe_20261011/execution_protocol_v1.json)、[默认CLI无执行验证](../../logs/e171_batch4_cost_probe_20261011/root_default_cli_validation_v1.json)。
- [契约32项当前源检查](../../logs/e171_batch4_cost_probe_20261011/contract_cpu_final_receipt_v1.json)、[执行器91项](../../logs/e171_batch4_cost_probe_20261011/runtime_cpu_checks_v1.json)、[独立源审查](../../logs/e171_batch4_cost_probe_20261011/independent_source_review_receipt_v1.json)、[独立10项数值负控](../../logs/e171_batch4_cost_probe_20261011/independent_batch4_cpu_controls_receipt_v1.json)、[独立9项终态负控](../../logs/e171_batch4_cost_probe_20261011/independent_batch4_terminal_cpu_controls_receipt_v1.json)、[新增10项schema控制](../../logs/e171_batch4_cost_probe_20261011/independent_batch4_stop_schema_controls_receipt_v2.json)。
- [本轮真实现场停止证明](../../logs/e167_solver_comparison_batch4_cost_probe_20261011/owned_process_stop_proof_v1.json)、[现场独立核验](../../logs/e171_batch4_cost_probe_20261011/independent_target_stop_review_v1.json)、[唯一实际入口](../../logs/e171_batch4_cost_probe_20261011/inference_entry_receipt_v1.json)、[父终态封印](../../bvh_output/official_diffsheg/e9_batch4_cost_probe_v1/runtime/terminal_manifest.json)、[工作阶段与资源](../../bvh_output/official_diffsheg/e9_batch4_cost_probe_v1/runtime/worker_report.json)、[所属监督回执](../../bvh_output/official_diffsheg/e9_batch4_cost_probe_v1/runtime/supervisor_receipt.json)。
- [独立终态v1拒绝](../../logs/e171_batch4_cost_probe_20261011/independent_batch4_terminal_review_receipt_v1.json)、[独立实际v2通过](../../logs/e171_batch4_cost_probe_20261011/independent_batch4_terminal_review_receipt_v2.json)、[成本规划与假设](../../logs/e171_batch4_cost_probe_20261011/observed_cost_capacity_planning_v1.json)、[3113项既有证据基线](../../logs/e171_batch4_cost_probe_20261011/preservation_baseline_v1.json)。
