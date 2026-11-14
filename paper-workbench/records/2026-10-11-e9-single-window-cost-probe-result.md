# E9首窗成本探针：真实GPU重放与同步计时

记录：R-2026-10-11-010；实验：E-168 v2；决策：D-121。承接[R009](2026-10-11-e9-single-window-cost-probe.md)，用户继续推进后，修复版完成一次本地RTX4070 SUPER只读推理与独立CPU审计。**200次实际模型批调用完成，冷首窗与E149归档逐字节一致，同步采样7.391秒；仅是单窗重放/成本证据。**

| 项目 | 实测结果 |
|---|---|
| 输入与算法 | 当前E9、开放Scott/Lawrence两片、seed144123、window0、RK4/50；无历史/暖场、一次；float32 `[2,34,192]` |
| 独立执行协议 | SHA `6e3da8885bc3f2d31ab1f3f66d46bd26c6b4954bc03f2e0ebbec92b82acb13aa`；仅目标就绪字段改变，CPU v2协议/83源/12输入保持 |
| 当前目标前门 | 7.438秒；同设备UUID `GPU-bc4f9c40-f506-4fe8-bb2f-ece2f24edb54`，实际所属wall/RSS停止及清理验证；无研究模型调用 |
| 采样 | 实际hook NFE200；同步采样7.391秒，含首采样内核与观察开销，使用缓存Mel/HuBERT；加载、条件准备、D2H、保存不在该采样计时内 |
| 总墙钟 | 父监督含启动/加载/哈希/保存/退出清理23.891秒；外层入口24.219秒；上限120秒未变 |
| 重放 | 全13,056个float32坐标bitwise一致，raw SHA `7770739533a1b1547dd92685c6f33c8b58d6737b83e9c238445c8cf92b829e6d`，RMS/max差0 |
| 零更新 | 编码器前后状态SHA均`47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`；无梯度/优化器/参数更新 |
| 资源 | CUDA allocated峰值675140096字节（643.864MiB），reserved698351616字节；父进程树RSS峰值1972363264字节；均在原2GiB/8GiB门内，不代表物理显存硬限制 |
| 退出与独立复核 | `completed=true`、`cleanup_verified=true`；PID32736、36456原生确认不存在；12输入/83源码与协议一致；独立23/23 CPU审计检查通过 |
| 旧证据 | 558项既有文件SHA保持，包含旧失败终态、CPU修复、旧单窗协议及论文正文；没有覆盖历史记录 |

独立审计回执SHA `ec89d8de12a4113eb36ba221aab82fac06326b9a7e4159b6684a5d99ebe156b3`。两次早期审计拒绝回执保留：冻结supervisor成功路径合法省略仅用于stop的空清理字段，以及相对CLI路径/绝对binding比较不兼容。仅新CPU审计helper适配，补用例后23项通过；没有改实际运行数据、科学门槛或重试模型。

此处7.391秒不能当作端到端语音生成延迟、稳态三重复效率或完整链耗时。首窗没有历史，不能代替有历史续写或完整50步归档门；也没有25步输出，因此不能回答25步非劣、加速倍数或质量提升。两条已开放训练片仅支持开发证据，正式泛化和自然度未评估。子阶段计时有0.000秒，表示本机计时分辨率内，不证明没有工作。

## D-121：直接进入完整质量优先对照

保留两片、两种子、各16窗和180唯一提交帧，另建一次完整25/50自身历史质量对照。顺序固定为50暖场、两种子完整50链、全量50 bitwise归档门、25暖场、两种子完整25链。正式质量/计时64窗共9600NFE，另2个暖场300NFE，总9900NFE/66窗/4链；最终必须由实际hook计数证明。自身历史取上一窗[:,10:30]，首30后续每窗10帧，前视不提交或反馈。

采用独立schema/目录/入口和完成/评分门，逐窗及逐链保存；旧E167三重复29100NFE与其负终态保持。继续保留原900秒、2GiB CUDA allocated、8GiB RSS、32MiB导出上限，停止计数上限10000但完整结果必须9900。一次时间仅作描述性对照，重复一致性标为未评估。

均匀NFE成本假设下，9900采样约365.855秒，旧29100约1075.391秒，另需加载/哈希/准备/保存/清理；这只是容量规划，实际25步与自身历史成本未知，不能据此保证完成或提高预算。原预算内的一次质量优先尝试有必要性，当前本记录只报告已完成单窗，不把后续设计写成已完成。如果以后另启进程补两重复并重新暖场，累计应如实报告29400NFE，不能冒充旧同进程29100。

完整质量面板继续报告姿态、速度、jerk、幅度、手指、表情与diversity，避免把少动视为质量提升。梯度优化支线缓后，旧数值FAIL/完整0/2、训练与封存保护保持。本轮未更新权重、默认推理或论文正式结果表。

## 证据入口

- [新目标准备与558项保持](../../logs/e167_solver_comparison_cost_probe_v2_20261011/preservation_baseline_v1.json)、[现场预检](../../logs/e167_solver_comparison_cost_probe_v2_20261011/target_preflight_completion_v1.json)、[另存执行协议](../../logs/e167_solver_comparison_cost_probe_v2_20261011/execution_protocol_v2.json)、[协议冻结回执](../../logs/e167_solver_comparison_cost_probe_v2_20261011/protocol_freeze_receipt_v1.json)。
- [单次入口回执](../../logs/e167_solver_comparison_cost_probe_v2_20261011/inference_entry_receipt_v1.json)、[完整父终态](../../bvh_output/official_diffsheg/e9_single_window_cost_probe_v2/runtime/terminal_manifest.json)、[实际采样/分阶段报告](../../bvh_output/official_diffsheg/e9_single_window_cost_probe_v2/runtime/worker_report.json)、[监督清理](../../bvh_output/official_diffsheg/e9_single_window_cost_probe_v2/runtime/supervisor_receipt.json)、[已封存输出](../../bvh_output/official_diffsheg/e9_single_window_cost_probe_v2/runtime/milestones/window_0001_output.npz)。
- [独立最终科学复核](../../logs/e167_solver_comparison_cost_probe_v2_20261011/independent_review_terminal_v2_verified.json)、[独立CPU检查](../../logs/e167_solver_comparison_cost_probe_v2_20261011/independent_probe_review_cpu_checks_v2_verified.json)、[审计入口](../../logs/e167_solver_comparison_cost_probe_v2_20261011/independent_probe_review_v2.py)。
