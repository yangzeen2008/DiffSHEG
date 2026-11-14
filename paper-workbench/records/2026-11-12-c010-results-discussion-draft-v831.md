# C-010 v831 · 本机 E9 尾噪声配对在内存门槛停止

2026-11-12 UTC。接续 [v830](2026-11-12-c010-results-discussion-draft-v830.md) 的单例三分支合同。新增独立本机 runner，复用原 UniDiffuser、RK4/50 采样和 CPU 评分器。合成验证覆盖首窗的姿态／表情反序、其余帧及另一模态固定、后续窗不改、三分支标签屏障的接受与拒绝。重新取出的条件 SHA 和 4000–4003 索引均匹配。测试约 7.55 秒。首次 fixture 因手录 SHA 多一位退出，在模型启动前据实际文件 SHA 修正并通过。 [runner](../../assets/c010_e9_tail_order_local.py)

正式诊断只启动一次。owner 检测到空闲显存 10,097 MiB。worker 通过本机 CUDA 和主存初始准入，绑定 E9 文件与严格 encoder 状态，进入基线首窗。第 25 次场前钩子检测到可用主存低于冻结的 12 GiB 下限并停止。钩子计数为 25，调用体已完成 24 次由钩子位置推得。未完成任何窗口或分支，未进入评分，零标签读取。worker 和 owner 原生退出码均为 1，owner 计时 11.563 秒。三条已观测子进程身份均已退出，Windows Job 成员为空。worker 回执记录其本次 RNG／flags 已恢复，在进程退出前仍有 670,041,088 字节 CUDA allocated 和 675,282,944 字节 reserved，进程内完全释放未获认证。 [claim](../../logs/c010_fm_e9_lookahead_tail_order_paired_LOCAL_20261112_v1/claim.json) · [停止原日志](../../logs/c010_fm_e9_lookahead_tail_order_paired_LOCAL_20261112_v1/generate.log) · [worker 退出](../../logs/c010_fm_e9_lookahead_tail_order_paired_LOCAL_20261112_v1/worker_exit.json) · [进程退出](../../logs/c010_fm_e9_lookahead_tail_order_paired_LOCAL_20261112_v1/generate_lifecycle.json)

本轮排除了“启动前快照通过就足以保证这台机器在模型热身阶段持续满足主存下限”的假设。现有回执定位到主存门槛，但未记录停止瞬间的具体可用字节，也无法分解 checkpoint 映射、模型初始化和其他本机程序的占用。没有配对输出，姿态、幅度、表情、接缝及全部 578 项配对代价均无新观测。自然度、协调和原 neural 最终 RNG／flags 仍未知。旧 I/AT 证据、STOP 和 claim 保留。本轮没有训练、更新或传输。

唯一下一步 `C010_FM_E9_LOCAL_RESOURCE_HEADROOM_DIAGNOSIS`。先核对该 worker 的主存占用路径和当时可用内存记录，再用独立的零场调用测量定位导入、加载及释放阶段的主存开销，分别记录系统可用量与进程 RSS。保留 12 GiB 下限，依据实际余量判断是否能在原资源边界完成该配对。原启动身份和 STOP 保留，不原样重启。
