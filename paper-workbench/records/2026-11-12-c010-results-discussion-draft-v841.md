# C-010 v841 · E9 同权重加载峰值下降约 601 MiB

2026-11-12 UTC。接续 [v840](2026-11-12-c010-results-discussion-draft-v840.md)，在独立本机进程完成一次零场调用验证。使用同一 E9 checkpoint、配置、UniDiffuser 源码和采样器。先在 meta 上构建模型，再以 `mmap=True` 读取 checkpoint，使用 `strict=True, assign=True` 绑定，释放 checkpoint 容器后转到 CUDA。所有 552 个参数和 8 个缓冲区均覆盖，形状、步长、dtype、存储别名关系和 eval／无梯度范围通过核验。CPU 与 CUDA 上的 encoder 状态摘要均为原 E9 的 `47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`。 [完整逐阶段记录](../../logs/c010_fm_e9_meta_assign_headroom_LOCAL_20261112_v1/measurement.json) · [加载入口](../../assets/c010_e9_meta_assign_headroom.py)

| 同一 E9 的零场加载 | v832 常规复制 | v841 meta＋mmap assign | 降幅 |
|---|---:|---:|---:|
| 进程 RSS 采样峰值，MiB | 1,721.61 | 1,120.86 | 600.75 |
| 进程 USS 采样峰值，MiB | 962.95 | 380.61 | 582.34 |
| CUDA encoder 常驻阶段的主存 RSS，MiB | 1,135.51 | 526.83 | 608.68 |
| 入场到最低采样的系统可用主存，GiB | 16.64 → 14.29 | 16.20 → 13.25 | — |

严格绑定阶段未创建常规 CPU 权重副本。新路径的 RSS 峰值仍出现在 CPU encoder 哈希读取映射页时。随后 CUDA 常驻时进程主存回落。系统可用主存的最低采样这次反而更低，两次全机负载不同，不能从这两次采样推断系统可用内存一定提高。进程 RSS 下降约 601 MiB 大于 v840 触线时的约 360 MiB 缺口，但相同全机负载及首窗峰值均未重测。当前证据支持用这条加载路径尝试减少自有占用，原 12 GiB 运行门槛仍须实测守住。

本轮用时 10.797 秒，原生退出 0，worker、owner 和全部观测身份退出。当前 worker CPU／CUDA RNG 和 flags 回读一致，释放后 CUDA allocated 与 reserved 为 0。此次没有进入场调用，无法外推实际采样结束前的 allocator 归零，也没有新增动作、质量代价、训练、标签、封存读取或传输。保留 v840 及此前 STOP、原质量成本和未知。 [冻结范围](../../logs/c010_fm_e9_meta_assign_headroom_LOCAL_20261112_v1/claim.json) · [退出回执](../../logs/c010_fm_e9_meta_assign_headroom_LOCAL_20261112_v1/lifecycle.json)

唯一下一步 `C010_FM_E9_HISTORY_FACTORIAL_META_REENTRY`。在新身份把本轮验证的加载方式用于 v840 冻结的 04000 历史四角，仅验证加载、权重与两种历史张量等价。实时资源准入通过后接续一次两交叉角，保持首段、条件、噪声、1,200 次场调用和全部成本。继续采样可用主存并守住原 12 GiB 下限，保留旧身份及所有 STOP。
