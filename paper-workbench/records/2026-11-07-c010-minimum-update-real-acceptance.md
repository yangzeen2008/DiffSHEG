# C-010：最小真实训练验收通过，I／AT 各一次原 Adam 更新

2026-11-07，按用户持续循环与“训练看情况追加”的条件指示，执行已冻结的独立最小更新单次合同。**64.843 秒完成两组共 8 次根前向／8 次整网 VJP／2 次真实 Adam 更新，全部通过。** 本轮确实更新了参数，不是零更新观察；五轮科学对照尚未启动，没有动作生成或质量评分。

## 实际完成的技术环节

I、AT 各从原 E9／完整 Adam1510 独立冷恢复，恢复锚点与初始仅参数哈希完全一致。每组按原 epoch10 顺序取前两个 batch128 微批、每微批顺序双分支，原完整九项、FP32、LR2e−5、累积后原 clip0.5 和第一分支 BN／RNG 提交保持。

| 原生／API 核对 | I | AT |
|---|---:|---:|
| 完整微批 | 2 | 2 |
| 根前向／VJP 尝试／VJP 完成 | 4／4／4 | 4／4／4 |
| 原 clip／Adam 尝试／Adam 完成 | 1／1／1 | 1／1／1 |
| API 原优化器构造／grad／clip／step／save | 1／4／1／1／1 | 1／4／1／1／1 |
| Adam 最终时刻 | 1511 | 1511 |
| 可能部分更新 | false | false |
| 生成／质量评分 | 0／0 | 0／0 |

Owner 为 `PASS_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE`，两组监督均 `PASS_STAGE_HANDOFF_ONLY`，worker 均为 `COMPLETE_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE_ONLY`。原生计数与 API 完成数精确一致，owner 认证实际更新为2，无部分更新或清理错误。

各组 model、完整 Adam 和**仅参数**哈希均实际改变；初始仅参数哈希两组一致，更新后的仅参数哈希两组不同。不能把这个差异当作 AT 优势或质量证据。

| 参数／缓冲证据 | I | AT |
|---|---|---|
| 初始仅参数哈希 | `de17114e…f24b4b` | 相同 |
| 更新后仅参数哈希 | `904640b7…4feb16` | `147b1d92…85a73f` |
| 两处 BN num_batches_tracked | 各3010→3012 | 各3010→3012 |

这验证了跨两个微批累积、实际裁剪／Adam、参数变化、每微批仅提交一次 BN 和干净梯度边界，而非只根据“调用过 step”推断成功。原始计数、哈希及全部 API 足迹保留在回执中。

## 保存、退出与资源

两份部分 epoch 快照各 1,878,147,680 字节，共 3,756,295,360 字节。worker 保存后使用 CPU mmap 重载，核对更新后的 encoder／Adam、原生计数和元数据；退出后本轮又完整流式重读两个文件，大小及 SHA-256 均匹配发布回执。还完整重哈希原 E9 checkpoint，确认其与原绑定完全一致，原权重未覆盖。

快照明确 `epoch_in_progress=10`、`completed_epoch=false`、`clean_update_boundary=true`、`automatic_resume=false`；不是完整 epoch10 训练端点。两组的3个登记身份分别退出，本轮按 PID／创建时间再次核对全部6个匹配身份均不存活。I 退出后才接 AT，没有组间模型或 optimizer 沿用。

实测最大全进程树 RSS 为 5,574,746,112 字节。22份遥测中的最大 CUDA allocated running-peak 样本为 7,659,927,040 字节，reserved 为 8,472,494,080 字节；没有另做最终 allocator 峰值采集，不将采样替代完整峰值追踪。原1200秒总限、420秒每组、RSS16 GiB／CUDA10与11 GiB／输出8 GiB／单文件3 GiB／60秒遥测保持。64.843秒包含冷恢复、哈希与磁盘保存，**不能直接乘755当稳态训练耗时**。

51份来源保持，v1–v4 原 STOP、v5 零更新 PASS、全部旧质量与成本数据保持。旧7组、9组 CPU 检查及旧观察均未重跑。本次没有失败修复、额外模型调用、自动重试或自动恢复队列。

## 科学边界与下一步

本次补齐了此前缺少的真实更新通路证据。它没有完成 epoch、验证训练长期稳定性或生成任何动作，也没有回答 AT 是否改善抖动、幅度、姿态、表情或协调；一步的参数差异无法区分训练不足与目标失配。

零更新和最小更新准入均到此收束，**不再增加 smoke、噪声或重复接口诊断**。真正未测的问题仍是已有 [等计算成本 I／AT 学习设计](2026-11-07-c010-antithetic-equal-compute-learning-design.md) 的学习→完整质量传递：固定各五轮／755更新、完整九项及相同计算控制，再按既有五核心与全部2890成本评价。

下一只依据该已固定设计，结合本次实际生命周期／资源证据，核对整轮训练、干净 epoch 保存、训练权限额度、完整风险／生成／标签屏障与自动评价的准入和执行预算，形成可审阅的有界执行工件。最小更新角色上限是每组一次，不能把它放进循环或复用到755步；完整训练及评价需要独立角色和合同。

现有完整对照提案仍是训练6020前向／6020 VJP／1510更新、评价24768前向、总10800秒。它未激活，当前最小训练 PASS 不授予自动扩展到该正式范围；完成其必要准入和具体工件后，正式／显著扩算力的执行仍需明确启动授权。用户允许依证据追加训练的澄清保持，不再使用永久“不训练”禁令。

证据：[原 owner PASS](../../logs/c010_antithetic_minimum_update_real_20261107_once_v1/owner_result.json) · [I 原生真实回执](../../logs/c010_antithetic_minimum_update_real_20261107_once_v1/MINSTEP_I/completion.json) · [AT 原生真实回执](../../logs/c010_antithetic_minimum_update_real_20261107_once_v1/MINSTEP_AT/completion.json) · [退出／快照与原父点重哈希](../../logs/c010_antithetic_minimum_update_acceptance_readback_CPU_20261107_v1/acceptance_readback_v1.json) · [下一步准入范围](../../logs/c010_antithetic_minimum_update_acceptance_readback_CPU_20261107_v1/next_step_v1.json) · [来源和历史证据保全](../../logs/c010_antithetic_minimum_update_acceptance_readback_CPU_20261107_v1/preserved_bindings_v1.json)
