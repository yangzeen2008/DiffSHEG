# R-2026-09-27-010：服务器磁盘清理

用户明确要求“先不要训练”，本轮仅检查与清理远程磁盘。**CLEANED_VERIFIED；没有启动训练、推理或CUDA计算。**登录口令仅用于交互认证，未写入脚本或记录。操作结束已断开SSH。

## 实际释放空间

以清理前后`df -B1`差值计算，合计释放 **10,030,747,648 bytes，约9.34 GiB**。目录统计/文件逻辑长度不能直接视作实际释放量。

| 分区 | 清理前已用 | 清理后已用 | 清理后可用 | 实际释放 |
|---|---:|---:|---:|---:|
| 系统盘 `/`，30 GiB | 18.98 GiB，64% | 9.70 GiB，33% | 20.30 GiB | 9.28 GiB |
| 数据盘 `/root/autodl-tmp`，544 GiB | 300.52 GiB，56% | 300.46 GiB，56% | 243.54 GiB | 65.1 MiB |

清理后记录写入造成数据盘约12 KiB正常变动，不影响上述四舍五入值。原始前后值见[完成回执](../../logs/server_cleanup_20260927/completion.json)及[最终检查](../../logs/server_cleanup_20260927/postcheck_result.json)。

## 已删除的内容

共268项，均按事前逐项名单删除，无通配符扩大范围：

- 191个`/tmp/pip-unpack-*`、`pip-install-*`、`pip-build-tracker-*`、`pip-ephem-wheel-cache-*`目录，约154天前遗留；目录及全部后代均超过7天未修改。盘点占用约9.23 GiB。
- 74个`/root/miniconda3/pkgs/`下的旧`.conda`/`.tar.bz2`下载包。保留解包后的包目录、环境及索引所需内容；未使用`conda clean --force-pkgs-dirs`。
- E140隔离目录中的`source_reference_bundle.zip`、`remote_runtime_overlay_final.zip`、`e140_completed_evidence.zip`，合计约65.2 MiB。三份远端SHA256均与本轮重新哈希的本地完整备份一致；保留已展开的源码、日志、结果和全部权重。

删除前再次检查没有安装/训练进程，没有打开的FD、工作目录或内存映射引用这些目标；拒绝符号链接、路径解析漂移、挂载点及近期修改。每项删除前回读inode/size/mtime，删除后确认路径消失。完整名单见[清理计划](../../logs/server_cleanup_20260927/cleanup_plan.json)。远端保留`/root/autodl-tmp/diffsheg_cleanup_20260927/approved_manifest.json`与`completion.json`。

## 保留与核验

- 保留全部原始数据和四版训练缓存、HuBERT缓存、运行环境、模型、源码及实验日志/结果。未按“旧”删除历史研究资产，也未删除整个E140隔离目录；该目录后续还有E142记录。
- 两个项目根下93个checkpoint文件的大小、mtime和inode前后完全相同。这里不是对93份权重做完整内容验证。
- E9与E140另做完整SHA256，分别仍为`7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9`和`e6fee009c43e708e5a6edffe5b468474494943d1b3699931d87e036e96ca7a8b`，与本地备份一致。
- 原`diffsheg`环境成功导入Torch/NumPy/LMDB；Python3.9.25、Torch2.1.0+cu121、NumPy1.26.4，CUDA未初始化。最终无安装/训练进程，剩余`/tmp/pip-*`目录为0。
- `/tmp/val_aud.tar.gz`和`val_lmdb.tar.gz`尚未证明与保留内容重复，本轮保留。历史模型约152 GiB、数据约139 GiB，不能仅凭容量认定无需保留。

只读ZIP索引检查发现6份旧`latest.tar`异常：`beat_FM_v1`、`beat_FM_v6_s20/s25/s35/s5`缺少可读ZIP结构，`beat_FM_v6`为零字节。**这些文件全部保留**，未尝试加载、修复或删除。缺中央目录只能说明标准加载失败，不能证明其中张量没有恢复价值；其他best也不保证是同一训练终点。完整结构检查见[原始结果](../../logs/server_cleanup_20260927/checkpoint_structure_result.json)。

本轮没有执行E154阶段0，也不改变其准备完成、真实模型待验证的状态。
