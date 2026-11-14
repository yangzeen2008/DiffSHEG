# C-010 v862 · 首窗生成和完整评分已接到同一本机 owner

2026-11-12 UTC。接续 [v861](2026-11-12-c010-results-discussion-draft-v861.md)。独立入口连接 v860 的三路窗口生成、已完成右臂基线及 v861 的完整评分。生成子进程持有 E9 绑定、原 CUDA 两份噪声摘要、原资源上限和 600 次场调用总上限。三个窗口须逐一落盘、回读文件和数组 SHA、核验首 20 帧硬历史和抽样。生成完整、子进程已退出且 RNG 与 flags 回读成功后，独立 CPU 评分进程才可读原开放目标。保留原 289 项、72 项自运动诊断和第 40 帧人工缝，判定使用首窗及第 30 帧首缝。 [冻结检查](../../logs/c010_fm_e9_terminal_warm_window_owner_LOCAL_20261112_v1/claim.json) · [实测回执](../../logs/c010_fm_e9_terminal_warm_window_owner_LOCAL_20261112_v1/result.json)

两个合成子进程经 Windows Job 的真实释放和归属检查执行，均原生退出 0，Job 成员清零。完整三臂清单通过，缺失一臂的清单在读取标签前被拒绝。生成、评分和 owner 保留各自期限，资源或任一阶段失败会保留 STOP，入口没有自动重试。此次只验证隔离执行和评分屏障，尚未实测真实 CUDA 加载、抽样重放、运行中的主存停机或真实动作评分。 [生成生命周期](../../logs/c010_fm_e9_terminal_warm_window_owner_LOCAL_20261112_v1/owned_fixture/worker_owner_receipt_v1.json) · [评分生命周期](../../logs/c010_fm_e9_terminal_warm_window_owner_LOCAL_20261112_v1/owned_fixture/scorer_owner_receipt_v1.json)

轮末主存样本约 14.48 GB，低于原 16.48 GB 入口，显存 10,101 MiB。已有 v840、v845 与 v855 的低主存证据，继续等可核验的持续主存恢复，避免重复启动。补集角仍先于新真实对照，保留原 12 GiB 运行下限、全部 STOP 和预算。模型、标签、训练、传输和新增动作评分均为零。自然度、协调及原 neural 最终 RNG／flags 仍未知。

唯一下一步 `C010_FM_E9_FIRST_WARM_D3_TARGET_DIRECTION_ATTRIBUTION`。从 v858/v859 已开放的两条件逐终点自能量及 GT 误差差值，求出目标向量对替换响应的内积，检验终点 32 的跨条件符号翻转来自目标方向项还是预测本身的变化。沿用全部固定替换对照及双臂代价，明确该诊断是否支持更换候选评价指标。
