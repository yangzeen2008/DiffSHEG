# C-010 v544 · 固定动作时，v5 成本是否响应音频重配

更新于 2026-11-12。逐项追溯冻结表的 289 个唯一数值字段，每个字段在 10 个片段与种子组合中各出现一次。**固定预测动作、参考动作、标定、骨架与评分帧时，核验的 289 个数值字段均无直接音频输入。** 这是评分定义的静态结论。原运行的 producer 认证仍为 false。

| 实际评分组 | 唯一字段 | 直接响应音频重配 | 输入和计算 |
|---|---:|---:|---|
| native173 | 173 | 0 | 原生姿态及导数误差、预测相邻转角、表情极值与幅度差，由动作、标定和固定时间支撑计算 |
| segment_errors | 64 | 0 | 同帧动作误差和导数误差按首次提交前后划分 |
| world_hand_errors | 52 | 0 | 用绑定骨架做 FK，比较腕点位置、导数模长与成对距离幅度 |

face_named 是已发布配对分析按字段名匹配 face 的计数子集。87 个字段包含在上述评分组中，其中 native173 为 63，segment_errors 为 24，合计每次配对 870 个坐标。它们衡量表情系数、幅度或其时间变化。conditions_sha256 与 noise_sha256 只在 produce 中校验格式并附入返回元数据，配对门可依赖这些标识拒绝不匹配输入。数值算术使用预测、参考、标定和骨架，时间来源为固定帧率和掩码。音频在真实生成中可改变动作，从而间接改变成本。

解析负对照固定同一预测和参考，令动作提示点在第 12 帧。匹配音频的提示点在第 12 帧，偏移对照在第 20 帧。在 15 fps 下，两者绝对时差为 0 与 8/15 秒。依上述定义，所有 289 个数值保持相同，时间配对已有变化。此例只检验可辨识性，未测真实语音协调或自然度。

讨论 v5 的 I / E9、AT / E9、AT / I 完整退化仍为 1,115、1,039、1,268/2,890，按表情命名子集为 263、257、431/870。保留全部收益、退化和三条 REGRESSION_STOP。动作幅度欠过方向、自然度、语音协调、原 producer 认证和原 neural 最终 RNG/flags 保持既有边界。未读音频或动作数组，未执行评分器、模型或训练，研究主机及研究数据传输均为零。

唯一下一步为 C010_IAT_BEAT_ALIGNMENT_FALSE_EVENT_CONTROL。按 BEAT 原始定义核验节拍对齐分数对音频偏移和额外未匹配事件的反应，明确未来协调对照须保护哪一类错误。

[289 个字段的算术依赖](../../logs/c010_IAT_published_cost_audio_pairing_invariance_JSON_20261111_v1/published_cost_audio_pairing_schema.csv) · [评分源码绑定和控制](../../logs/c010_IAT_published_cost_audio_pairing_invariance_JSON_20261111_v1/iat_published_cost_audio_pairing_invariance.json) · [唯一下一步](../../logs/c010_IAT_published_cost_audio_pairing_invariance_JSON_20261111_v1/next_single_unit.json)
