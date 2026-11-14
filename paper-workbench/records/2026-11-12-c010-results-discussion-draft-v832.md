# C-010 v832 · 本机 E9 的零场调用主存剖面

2026-11-12 UTC。接续 [v831](2026-11-12-c010-results-discussion-draft-v831.md) 的首窗主存 STOP。检验同一 E9 初始化路径是否会在场调用前用尽可用主存。新进程保留 12 GiB 可用主存下限、8 GiB RSS 上限、原显存上限及 90 秒时限。只运行一次，复用原条件、配置、模型构建、checkpoint 映射和严格 encoder SHA，初始化采样器后释放。无场调用、标签、动作或优化器步骤。 [测量入口](../../assets/c010_e9_local_headroom.py) · [冻结 claim](../../logs/c010_fm_e9_local_headroom_LOCAL_20261112_v1/claim.json)

初始可用主存 16.64 GiB，最低阶段读数 14.29 GiB，出现在 encoder 严格复制后、checkpoint 映射仍在时。可用主存较初始少 2,405 MiB，离门槛仍有 2,347 MiB。CPU 模型构造阶段 RSS 与 USS 各增加约 620 MiB。已映射的权重复制使 RSS 再增加约 600 MiB，USS 未变。释放映射使 RSS 回落约 600 MiB，主机可用主存当时回升 537 MiB。空闲对照及其他阶段的主机可用量也有变化，因此这些系统差值包含外部波动。进程读数能定位本次加载的工作集峰值，无法分摊 v831 当时的系统内存跌幅。 [完整阶段读数](../../logs/c010_fm_e9_local_headroom_LOCAL_20261112_v1/measurement.json)

CUDA 常驻 encoder 的已分配与保留内存约 607 MiB 和 612 MiB。释放后两项为 0，当前 worker 的 flags 回读一致。原生退出 0，三条观测进程身份和 owner 均已退出，耗时 14 秒。v831 停止瞬间的可用主存仍未知。这次零场调用通过缩小了加载可行性的疑问，首窗真正执行期间的余量仍需实测。姿态、幅度、表情、协调、接缝和 578 项质量代价均无新观测。自然度、协调和原 neural 最终 RNG／flags 的未知保持。旧 I/AT、STOP 和 claim 保留，训练和传输为零。 [退出回执](../../logs/c010_fm_e9_local_headroom_LOCAL_20261112_v1/lifecycle.json)

唯一下一步 `C010_FM_E9_TAIL_ORDER_PAIR_HEADROOM_REENTRY`。在新身份保留原三分支、一次运行和完整质量合同，记录加载至首窗场调用的可用主存、RSS 和首次触线的实际字节，并修复异常清理后 CUDA 残留的回执路径。把本次 16.64 GiB 入场读数作为同路径可参考的实际起点，结合紧邻启动的读数和运行中原 12 GiB 下限做准入。只在观察到相近或更高余量时接续一次；未达到则记实际差距，避免启动后再触发同一资源 STOP。v831 原运行不可原样重启。
