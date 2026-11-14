# C-010 v493 · 整窗幅度改善和局部退化

更新于 2026-11-12。沿用 v5 和原 I/AT 完整对照。按录制、种子和左右侧对齐 20 个组合，在每个组合核对 60 帧整窗及六个 10 帧块的已发布幅度绝对误差。两套代理分别是原生手臂关节角度和世界坐标手部成对距离 RMS。核验了 280 个唯一代价坐标和三组差值。以下计数对每个组合用原严格方向，任一块退化即计入。

| 比较 | 幅度误差代理 | 整窗改善 | 改善中有块退化 | 整窗退化 | 退化中有块改善 | 整窗持平 |
|---|---|---:|---:|---:|---:|---:|
| AT_vs_I | native | 10 | 7 | 10 | 10 | 0 |
| AT_vs_I | world | 9 | 8 | 11 | 11 | 0 |
| I_vs_E9 | native | 8 | 8 | 12 | 11 | 0 |
| I_vs_E9 | world | 9 | 9 | 11 | 9 | 0 |
| AT_vs_E9 | native | 9 | 9 | 11 | 10 | 0 |
| AT_vs_E9 | world | 9 | 9 | 11 | 9 | 0 |

AT 相对 I 的世界坐标手部整窗误差有 9 个改善，其中 8 个仍有至少一个 10 帧块退化，超过预设的半数。同一比较的原生角度指标为 7/10。反方向也存在，11 个世界坐标整窗退化的组合均有至少一个局部块改善。相对 E9，I 与 AT 的世界坐标整窗改善也都伴随至少一个局部退化。

本轮确定了在已测面板用整窗方向代替局部检查会漏掉多少已记录代价。整窗统计包含跨块帧对并取相对 GT 的绝对误差，现有结果尚不能把同现现象归于某个跨块变化，也无法识别欠幅、过幅或 FM 段内抖动的成因。固定训练日程和两种子限制了范围。自然度、协调与原 neural 最终 RNG/flags 保留未知，原三个 REGRESSION_STOP 和全成本保留。本轮没有新增动作观测。

唯一下一步为 `C010_IAT_WORLD_RMS_CROSS_BLOCK_IDENTIFIABILITY`，检验一组真实公开的 21 项 RMS 绝对误差是否允许跨块距离变化方向相反的两个构造。

[完整整窗与块对照](../../logs/c010_IAT_full_window_amplitude_block_masking_JSON_20261111_v1/amplitude_full_window_block_signs.csv) · [计数与证据](../../logs/c010_IAT_full_window_amplitude_block_masking_JSON_20261111_v1/iat_full_window_amplitude_block_masking.json) · [唯一下一步](../../logs/c010_IAT_full_window_amplitude_block_masking_JSON_20261111_v1/next_single_unit.json)
