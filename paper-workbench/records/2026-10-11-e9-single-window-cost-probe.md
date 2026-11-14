# E9首窗成本探针：启动终态与Windows心跳修复

记录：R-2026-10-11-009；实验：E-168；决策：D-120。承接[R008](2026-10-11-e9-local-gpu-bounded-attempt.md)，用户继续推进后实现并冻结单窗探针，执行一次本地入口。**该入口在模型加载前因心跳文件替换被Windows拒绝访问而停止；没有取得真实采样耗时或重放结果。** 保留已消费的v1及负终态，随后只在CPU完成独立v2修复，本轮没有模型重试。

## 已执行范围与终态

| 项目 | 实际证据 |
|---|---|
| 固定设计 | E9、开放Scott/Lawrence两片、seed144123、window0、RK4/50、float32 `[2,34,192]`；无历史、无暖场、一次重复；计划200次批场调用 |
| 资源上限 | 120秒含身份哈希、加载、保存与清理；2GiB CUDA allocated、8GiB主机RSS、32MiB导出；不延长预算 |
| 新现场预检 | RTX4070 SUPER，UUID `GPU-bc4f9c40-f506-4fe8-bb2f-ece2f24edb54`；7.063秒，设备身份与所属wall/RSS停止验证，无网络前向 |
| v1准备 | 37/37 CPU检查；默认入口无Torch/权重加载/输出；新协议绑定12输入与83源码，SHA `fadf11d260da17e4694c759e84ff55d32bff580380043ce0e46b926a9f470369` |
| 单次入口 | 父监督3.188秒含清理，外层3.500秒；`WORKER_EXIT_NONZERO`，worker退出码1；父入口返回了partial清单，不能以入口退出码0判定成功 |
| 首因 | 初次`input_identity_hashing`时`os.replace`心跳文件报`PermissionError / WinError 5`；不是墙钟、显存或模型质量停止 |
| 模型调用 | 失败回执计数0，封印trace和冻结控制流确认尚未到checkpoint反序列化或TorchBackend构造；没有优化器或模型更新 |
| 清理 | `cleanup_verified=true`，清理0.016秒，remaining running/zombie为空；独立Windows原生查询确认PID28992、560均不存在 |
| 科学观察 | 完成窗0，无输出NPZ或readonly封印；采样秒数、冷窗归档重放、参数前后身份均null，25/50质量未评估 |
| 历史保持 | 280项旧证据SHA一致；独立复核12输入/83源码与已消费协议一致；旧E167六项运行文件、R007/R008及论文正文不变 |

`200`是计划NFE，不能写成实测完成；heartbeat seq151也不能换算模型调用。这里的零前向依据失败计数和实际控制流，而不是仅依据CUDA allocated为0。设备预检使用过CUDA身份接口，不等于研究模型运行。3.188秒是失败启动总墙钟，不能填为RK4/50采样成本。

## CPU修复与独立验证

v2在新文件和新scope实现，v1源码、协议和终态保持。仅对Windows短暂访问/共享冲突重试同一心跳文件替换：最多5次，请求等待5/10/20/40ms，每次检查原120秒deadline和所属stop标记；持久或其它错误继续失败。它不重试模型任务，不放宽原重放门，也不延长计算预算。75ms是请求sleep的总和，**不是实际墙钟上限**；Windows调度可能更慢。

47/47 CPU回归通过。另以实际所属CPU worker制造20轮25ms的Win32慢读句柄（不共享删除）及200次高频更新：旧writer实际报WinError5，修复writer完成，观测回执记221次成功更新，最大3次替换尝试，父监督4.187秒完成并验证清理；无Torch、模型模块、检查点或CUDA调用。计数与心跳序号均只属于CPU文件I/O夹具。

独立6/6检查进一步使用真实Windows共享锁：短暂锁前两次拒绝、第三次成功；永久锁5次拒绝后退出，旧心跳保持且临时文件清理。永久锁实际约0.109秒，说明不能将75ms声称为硬墙钟上限。原deadline、stop及非短暂错误拒绝门亦通过。原调用失败时是谁持有文件句柄没有记录；这些夹具证实共享读取可复现同类错误与修复行为，不唯一归因于某个现场进程。

v2协议SHA `de75665544ad885f71abc35b6162ff2d1fa7ba775695fdd99ce475083acf63bc`，保持`execution_ready=false`、`target_preflight=null`，runtime目录不存在；默认入口2.156秒不导入Torch，未就绪执行2.219秒在任何模型加载或运行目录创建前拒绝。47项原日志1.803秒；91项旧v1/80源绑定亦保持。开发期辅助汇总脚本的CRLF/UTF8读取问题单独保留并修正，未改变已通过原日志、已消费v1或重跑模型。

## 与论文主题的关系及D-120

本轮消除了获取效率证据时的一个执行故障，尚未回答“减少流匹配积分步数能节省多少时间、会付出什么动作与表情质量代价”。这些工程检查不能写成算法贡献、25步非劣、连续性提升、正式效率表、自然度或泛化证据。

D-120：下一轮先为修复版完成当前目标前门、另存执行就绪协议，在新目录只做同一200NFE/120秒冷首窗探针；本轮不追加模型执行。得到实际封存输出与同步计时后，立即回到完整两种子、两片、16窗、180提交帧的25/50自身历史质量对照，先完成全50步归档门，再生成25步新历史。保留姿态、速度、jerk、幅度、手指、表情与diversity联合指标。

若完整三重复29100NFE方案不适合原预算，必须另冻结版本，不能修改旧E167或截短链冒充完成。可先安排完整一次质量对照9600NFE（两个暖场另300），保存所有窗口与完整质量面板，再补两次计时重复；当前仅是容量规划方向，未执行或获准扩预算。首窗尚未取得时不做速度外推。梯度优化支线继续缓后，旧数值FAIL/完整0/2保持，训练、默认推理及封存输出保护不变。

## 证据入口

- [v1执行器](../../assets/run_e9_single_window_cost_probe.py)、[37项检查](../../tests/regression/e9_single_window_cost_probe_checks.py)、[CPU准备回执](../../logs/e167_solver_comparison_cost_probe_20261011/single_probe_cpu_preparation_receipt_v1.json)、[已消费小协议](../../bvh_output/official_diffsheg/e9_single_window_cost_probe_v1/protocol.json)。
- [现场预检](../../logs/e167_solver_comparison_cost_probe_20261011/target_preflight_completion_v1.json)、[单次入口回执](../../logs/e167_solver_comparison_cost_probe_20261011/inference_entry_receipt_v1.json)、[父终态](../../bvh_output/official_diffsheg/e9_single_window_cost_probe_v1/runtime/terminal_manifest.json)、[失败首因](../../bvh_output/official_diffsheg/e9_single_window_cost_probe_v1/runtime/failure.json)、[监督清理](../../bvh_output/official_diffsheg/e9_single_window_cost_probe_v1/runtime/supervisor_receipt.json)。
- [独立终态审计](../../logs/e167_solver_comparison_cost_probe_20261011/independent_review_terminal_v1.json)、[零前向失败范围](../../logs/e167_solver_comparison_cost_probe_20261011/independent_failure_scope_v1.json)、[独立审计10项CPU检查](../../logs/e167_solver_comparison_cost_probe_20261011/independent_review_cpu_checks_final_v1.json)。
- [v2执行器](../../assets/run_e9_single_window_cost_probe_v2.py)、[v2回归检查](../../tests/regression/e9_single_window_cost_probe_v2_checks.py)、[47项原日志](../../logs/e167_solver_comparison_cost_probe_20261011/single_probe_v2_cpu_checks_v1.log)、[实际CPU共享冲突观测](../../logs/e167_solver_comparison_cost_probe_20261011/owned_heartbeat_contention_cpu_v2/fixture_observation.json)、[CPU监督终态](../../logs/e167_solver_comparison_cost_probe_20261011/owned_heartbeat_contention_cpu_v2/supervisor_receipt.json)、[独立文件锁复核](../../logs/e167_solver_comparison_cost_probe_20261011/independent_heartbeat_v2_cpu_review_v1.json)。
- [v2未就绪协议](../../bvh_output/official_diffsheg/e9_single_window_cost_probe_v2/protocol.json)、[v2完整CPU准备回执](../../logs/e167_solver_comparison_cost_probe_20261011/single_probe_v2_cpu_preparation_receipt_v1.json)、[独立复核汇总](../../logs/e167_solver_comparison_cost_probe_20261011/independent_probe_review_summary_v1.json)。
