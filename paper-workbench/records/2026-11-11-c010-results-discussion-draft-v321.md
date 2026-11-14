# C-010 结果与讨论 v321 · FP64 组装误差上界低于四项实际投影越门距离

2026-11-11，触发 UTC 2026-11-11T06:53:26.063Z。接续 [v320 安装前 STOP](2026-11-11-c010-results-discussion-draft-v320.md)。仅核对已存中点系数、梯度 Gram 对角、状态范数回执和构造源码。精确有理数复核十个理想响应。用一整个 FP64 ulp、保守非负平方和归约界、FP32 次正规数扩宽误差余量，向外约束系数转换、十项乘加和最终 FP64 状态加法。逐步递推独立验证闭式界。 [误差证书](../../logs/c010_v320_saved_fp64_assembly_bound_JSON_20261111_v1/v320_saved_fp64_construction_error_bound.json)

**冻结假说在明确的 CPU 算术模型下得到支持。** 组装误差的 L2 上界为 4.6045191e-14。四项投影的最小越门距离均超过其 FP64 点积误差上界，最小倍数约 4140。这里的越门距离已经扣除已表示点积区间的不确定度。

| 失败读数 | 区间距原容差带 | FP64 组装导致的投影误差上界 | 距离与上界之比 |
|---|---:|---:|---:|
| LeftHand/free_internal/pair_max | 2.2426789e-07 | 1.3963406e-11 | 16061 |
| LeftHand/free_internal/derivative3/prediction_RMS | 1.0535779e-05 | 7.3536695e-10 | 14327 |
| LeftHand/free_internal/derivative3/uncentered_alignment_cosine | 2.7208192e-08 | 6.5725856e-12 | 4140 |
| LeftHand/prefix_crossing/derivative3/uncentered_alignment_cosine | 4.0237126e-07 | 3.715666e-12 | 108290 |

给定记录的 CPU 乘加路径与上述算术假设，最后一次 FP32 转换贡献了足以产生这些越门的投影偏移。逐坐标量化方向仍未知。此分析没有重新读取参数数组、远端调用或新增有限端点。v320 的 STOP 和 claim 留档，v317 原基点 36 项越门升高、5 项余弦下降与直接对照 8 项越门升高、17 项余弦下降保留。自然度、语音协调、跨样本转移和原 neural 最终 RNG/flags 保持未知。

唯一下一步使用 v320 十项已存实际投影的中心值，冻结一次有符号残差补偿。只构造一个新候选，仍用原十项实际投影门限及两个半径，合格后才测一次原冻结有限端点和完整代价。 [冻结下一单元](../../logs/c010_v320_saved_fp64_assembly_bound_JSON_20261111_v1/next_single_unit.json)
