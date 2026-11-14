# 2026-09-22 本地目录整理

范围仅为 `F:\study\DiffSHEG`；未连接、修改或清理服务器。

## 已完成

1. 根目录五个回归检查模块迁入 `tests/regression/`，修正相互导入及真实片段的仓库根路径。
2. 增加 `python -m tests.run_checks` 统一入口和 VS Code 测试任务，77 项检查全部通过，无跳过。
3. 修正 `.gitignore` 中旧 `test*` 规则对测试源码的隐藏；保留环境和下载载荷忽略规则。
4. 历史服务器上传工具改为从测试新路径取文件，保持原远程目标路径不变；未执行部署。
5. 三个下载包从根目录移到 `archives/downloads/`，逐个比对移动前后 SHA-256，一致。
6. 新增 `paper-workbench/storage.md`、`assets/README.md`、`tests/README.md`、`archives/README.md` 导航，链接至总入口。
7. 更正 `docs/server_guide.md` 中过期的“可删除全部 checkpoint/缓存/环境”建议。

## 归档清单

以下只是移动，未节省磁盘空间；恢复原位置时可将对应文件移回根目录，禁止覆盖已有同名文件。

| 原根目录文件名（新父目录统一为 `archives/downloads/`） | 字节数 | SHA-256 |
|---|---:|---|
| `diffsheg_ckpt.zip` | 3470073408 | `1B9D109F369DEB56DC1157EEF456F989845BD62674C62B0F320F68CEE95A63FA` |
| `aud_feat_cache-20260426T150822Z-3-001.zip` | 1179350493 | `2DD6AF950062FBCE730AFAC50F6FC6EB29A8BBC9CD1F835207B925E90F7E9896` |
| `bvh_rot_cache-20260426T150822Z-3-001.zip` | 473701471 | `9A56BC0EBD340B633DEEF2E7F44BA308C289A8A25057742BA22A67C50B8E6810` |

`diffsheg_ckpt.zip` 含原作者 BEAT/TalkSHOW 权重。原 `diffsheg_ckpt_extracted/` 为空，不能据此删 ZIP。
另两包的 LMDB 大小/位置不与当前发现的本地 LMDB 对应，未认定为重复。

## 可清理项与实际执行状态

**删除操作被执行环境策略拦截，整个删除命令未启动；本次未删除任何文件，实际释放 0 字节。**
不通过其他工具绕过限制。下表是已核验的候选项，不是已删除清单。

| 候选路径 | 数量/大小 | 核验与注意事项 |
|---|---|---|
| `bvh_output/root_motion_validation/lookahead4_visual/chain_0/frames/` | 220 张，316362713 字节 | 全速及慢放成片完整解码通过；保留 BVH、音频、metadata 与渲染脚本 |
| `bvh_output/root_motion_validation/lookahead4_visual/chain_3/frames/` | 220 张，316505817 字节 | 同上 |
| 源码下 `__pycache__/`、`.pyc` | 小体积 | 可重新生成；不清理 `.venv` |
| `diffsheg_ckpt_extracted/` | 空目录 | 尚保留 |
| `results/beat_34/test_on_val_GT/beat_FM_aa_x0_aligned_v1/fixStart24/BestPCK_e479_sequential_overlap24_preflight100_gt_v1/expression/00076.npy.part` | 0 字节 | 空下载残片；尚保留，不等同于完整结果 |

两组逐帧缓存合计 632868530 字节（约 603.55 MiB）；若之后人工清理，只删上述 `frames/`，不要删其父目录。
再次清理前须确认没有渲染/编码/下载进程占用。
这两组帧可用 `assets/render_lookahead_review.py --case <对应目录>` 经 Blender 后台脚本重新渲染；成片及关键预览保留。

## 明确保留

- 所有 checkpoint（含有效 sync-v1 基线、lookahead4 pilot、旧口径负例）及 opt 配置。
- 原始数据、统计量、缓存版本清单和已有训练缓存。
- 推理结果、最终对比视频、关键预览图、审计报告、日志、论文材料。
- 原始及 Rocketbox Blender 资源、`.blend1` 备份、虚拟环境。
- 当前工作区已有源码改动；未重置、提交、覆盖为旧版本或清理未跟踪实验产物。

既有大体积数据和运行路径保持不变；`assets/` 暂以分类索引整理，不批量移动相互导入的历史脚本。
