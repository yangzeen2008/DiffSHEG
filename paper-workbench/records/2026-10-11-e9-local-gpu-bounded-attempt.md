# E9连续生成质量与效率对照：本地GPU有界尝试

记录：R-2026-10-11-008；实验：E-167；决策：D-119。承接[R007本地准备](2026-10-11-e9-closed-loop-quality-efficiency-preparation.md)，按用户“继续推进”在本地RTX 4070 SUPER完成现场预检并执行一次只读推理。**运行触发900秒父墙钟上限，完整输出未封存；当前为`RESOURCE_WALL_STOP_NO_SCIENTIFIC_RESULT`。** 本次不是模型质量失败，也没有25/50步质量或实测加速结论。

## 已发生的执行与证据

| 项目 | 实际结果 |
|---|---|
| 目标 | 本地RTX 4070 SUPER，12878086144字节，UUID `GPU-bc4f9c40-f506-4fe8-bb2f-ece2f24edb54`；未连接云服务器 |
| 环境 | Python3.9.13、Torch2.1.0+cu121、CUDA12.1、cuDNN8801、NumPy1.26.4；Windows-10-10.0.26220-SP0 |
| 现场前门 | 8.657秒，所属设备探测进程有界完成；实际CPU墙钟/RSS停止均清理，0.578/0.235秒；不证明物理VRAM硬上限 |
| 独立执行协议 | SHA `45903f647025d922a175bcaa6e0e3944f1e6703326051223663f4b9cf7350c94`；仅改变旧CPU协议的status/execution_ready/target_preflight三个字段 |
| 科学设计 | 固定E9、开放Scott/Lawrence片段、两个种子、自身历史25/50步、原三重复顺序、50完整bitwise归档门及900秒/30000calls/32MiB预算均未变 |
| 真实终态 | `AGGREGATE_WALL_DEADLINE`；父监督含清理900.079秒，外层入口900.344秒；清理0.063秒，`completed=false`、`cleanup_verified=true` |
| 资源观察 | 父进程树RSS峰值1951010816字节；报告CUDA allocated峰值675140096字节、reserved698351616字节；未触发8GiB RSS或2GiB allocated停止 |
| 零更新与清理 | 监督回执optimizer_updates=0；PID24360/15520在终态OS与nvidia-smi名单均不存在，remaining running/zombie均空；其他桌面GPU进程仍存在 |
| 证据保持 | 207项既有文件SHA一致，包括80份冻结研究源、旧协议、既有结果与论文正文；E9及12输入随后由独立CPU审计核对 |

执行器最终只有`execution_started.json`、`heartbeat.json`、`parent_failure.json`、`stop_requested.json`、`supervisor_receipt.json`、`worker.log`六个文件。没有`failure.json`、`partial_outputs.npz`、`normalized_outputs.npz`、`timing.json`或`runtime_completion.json`。生产CPU评分入口未启动。

`parent_failure.json`中的通用信息“Supervisor did not verify complete owned-process cleanup”来自完整发布门的组合检查，不能解释成清理失败：实际首因是父墙钟截止，清理回执为真。最后heartbeat序号1977仅是遥测序号，**不能换算场调用量、完成窗口、50步重放是否接受或25步是否开始**；这些均为`UNOBSERVED`。29100是协议计划调用量，不能写成实测完成调用量。

## 与论文主题的关系和下一步

本轮原本要回答“固定E9减少积分步数的采样时间收益和动作/表情质量代价”。真实执行尚未交付这个答案，不能填入论文效率表、宣称25步非劣或更改默认推理。两条已见train片即使完成，也仅提供开发证据，不能证明总体泛化或自然度。

暴露的实际问题是观察与保存：窗口输出和计时只在内存中累积，父强停前没有已封存的阶段结果。本轮继续在CPU补齐独立版本的逐窗/逐链里程碑保存与硬停止复核，使后续有界尝试至少能报告真实完成范围。保留旧研究源和本次负终态；新版本仍须另冻结协议、输出目录与目标前门。**本轮不GPU重试、扩预算、训练或读取sealed输出。**

独立CPU审计的进一步收敛建议是：下一版本先冻结一个200NFE的首窗RK4/50成本探针，保存双片34帧原始输出、归档一致性和同步耗时。它只回答首窗可执行成本与重放，不作25/50质量比较、连续链成本或正式效率结论。本轮未执行这个探针，也未改变原E167比较门。

## 本轮继续完成的CPU修复

独立版本`run_e167_observable_v2.py`已完成逐窗输出、实际NFE/累计NFE、步骤/种子/重复号、同步采样时间的持久化；完整链和50步归档门分别封印。9/9项CPU检查通过，原始测试25.299秒、外层25.719秒；合成数据上的全部float32输出、调用序列和三次重复顺序与原调度器一致。29100在此只表示CPU夹具调用计数，不能补为本次GPU的实际调用量。

另以实际所属CPU子进程验证强停：3秒父墙钟停止并清理后，3个已封印合成窗和累计600个夹具调用仍可复核，第四窗及最终调用量明确未知，终态为partial。没有Torch/CUDA或真实模型调用。这验证了证据保存接口，不证明GPU采样输出或完整对照质量。

保存移出采样计时，计入原900秒含保存总预算；NPZ和JSON统一计入32MiB累计导出额。中断的pending或无完成封印的输出不计为完成窗；父终态小型账目保存另记耗时，不进行追加模型计算，也不能把partial升级为科学完成。新增观察与保存不能声称没有性能影响。

默认入口由根代理实际核验为`OBSERVATION_V2_CPU_PREPARED_NOT_EXECUTABLE`，无Torch、权重加载、模型调用或文件输出；GPU入口明确拒绝。原GPU目录六项文件、80冻源及207既有证据保持。开发期两个预算拒绝测试因捕获不同import别名的异常类而误报，旧测试/失败记录保留，最终仅修正断言后9/9通过，修复runner无须变更。

下一单窗设计卡已保存：固定原E9和seed144123、window0、RK4/50、双片批次`[2,34,192]`，无历史、无暖场、仅一次，计划200次场调用与120秒含启动/保存预算。它绑定旧归档冷窗原始SHA、统计和源码身份，但当前只是`CPU_DESIGN_ONLY_NOT_EXECUTABLE`：小探针入口、新可执行协议/目录及当前目标前门仍待完成，真实GPU调用为0。本轮没有重试。

## 证据入口

- [现场预检生成器](../../logs/e167_solver_comparison_local_gpu_20261011/prepare_target_preflight_v1.py)、[6项CPU预检检查](../../logs/e167_solver_comparison_local_gpu_20261011/launcher_cpu_checks_v1.json)、[真实现场完成回执](../../logs/e167_solver_comparison_local_gpu_20261011/target_preflight_completion_v1.json)、[所属停止证明](../../logs/e167_solver_comparison_local_gpu_20261011/owned_process_stop_proof_v1.json)。
- [已消费的目标协议](../../logs/e167_solver_comparison_local_gpu_20261011/target_protocol_v1.json)、[单次入口](../../logs/e167_solver_comparison_local_gpu_20261011/execute_once_v1.py)、[实际入口回执](../../logs/e167_solver_comparison_local_gpu_20261011/inference_entry_receipt.json)、[本次外层终态](../../logs/e167_solver_comparison_local_gpu_20261011/attempt_finish.json)。
- [父监督终态](../../bvh_output/official_diffsheg/e9_solver_closed_loop_v1/runtime/supervisor_receipt.json)、[发布门拒绝](../../bvh_output/official_diffsheg/e9_solver_closed_loop_v1/runtime/parent_failure.json)、[最后遥测](../../bvh_output/official_diffsheg/e9_solver_closed_loop_v1/runtime/heartbeat.json)、[GPU工作日志](../../bvh_output/official_diffsheg/e9_solver_closed_loop_v1/runtime/worker.log)。
- [当前OS/GPU所属PID与207项保持核验](../../logs/e167_solver_comparison_local_gpu_20261011/post_execution_preservation_v1.json)、[独立CPU科学复核入口](../../logs/e167_solver_comparison_local_gpu_20261011/independent_scientific_review_v1.py)、[实际独立终态审计](../../logs/e167_solver_comparison_local_gpu_20261011/independent_review_terminal_v1.json)。独立审计SHA为`1e629210bf92b5422dac3d4f71162702abb29c1a7a0c183149b7889024bed20f`；Windows原生OpenProcess/GetExitCodeProcess另行确认两个PID不存在，没有模型/CUDA调用。
- [独立观察修复runner](../../logs/e167_solver_comparison_local_gpu_20261011/run_e167_observable_v2.py)、[修复设计与边界](../../logs/e167_solver_comparison_local_gpu_20261011/observable_v2_design_v1.json)、[9项原始日志](../../logs/e167_solver_comparison_local_gpu_20261011/observable_v2_cpu_checks_final_v1.log)、[最终CPU回执](../../logs/e167_solver_comparison_local_gpu_20261011/observable_v2_cpu_checks_final_v1.json)、[实际CPU硬停范围](../../logs/e167_solver_comparison_local_gpu_20261011/observable_v2_owned_hard_stop_v1/scope.json)、[保存的partial终态](../../logs/e167_solver_comparison_local_gpu_20261011/observable_v2_owned_hard_stop_v1/milestones/terminal_manifest.json)。
- [下一单窗探针设计卡](../../logs/e167_solver_comparison_local_gpu_20261011/single_window_cost_probe_design_v1.json)。
