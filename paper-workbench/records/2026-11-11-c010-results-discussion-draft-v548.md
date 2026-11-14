# C-010 v548 · RMS 回溯重复事件可以反转 BeatAlign 排序

更新于 2026-11-12。**固定 16 kHz 音频时钟，三个原始起音 [10, 11, 20] 回溯为 [8, 8, 18]。作者存档的逐事件均值让第 8 个音频索引获得 2/3 权重。改为每个回溯索引等权后，两个右腕候选的评分顺序反转。**

librosa 0.8.0 在固定的 22 点 RMS 包络中找到极小值索引 8、18，并加上索引 0 作为回溯边界。fix_frames 对候选极小值集合去重。随后 match_events 在 right=False 下独立处理每个原始事件，允许多个查询选择同一个前序极小值。返回的是每个事件对应的极小值，索引 8 因此保留两次。作者的 GAHR 路径把回溯后的音频作为查询，逐项求到最近右腕事件的高斯分数，再除以查询数。 [RMS 回溯](https://github.com/librosa/librosa/blob/f76aeee5d018fc36d3aa3e4d4e9ad7851755cefb/librosa/onset.py#L404-L414) · [候选索引整理](https://github.com/librosa/librosa/blob/f76aeee5d018fc36d3aa3e4d4e9ad7851755cefb/librosa/util/utils.py#L575-L597) · [逐事件匹配](https://github.com/librosa/librosa/blob/f76aeee5d018fc36d3aa3e4d4e9ad7851755cefb/librosa/util/matching.py#L292-L373) · [作者 GAHR](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/utils/metric.py#L143-L175)

固定 hop=512 样本、右腕 15 fps、σ=0.3 秒，两个候选分别只有第 4 帧或第 8 帧的一个动作事件。音频回溯索引 8、18 对应 0.256 和 0.576 秒。四个分数的指数以有理数计算，指数函数用 50 位十进制求值。

| 查询规则 | 音频索引 | 腕部第 4 帧 | 腕部第 8 帧 | 得分较高 |
|---|---|---:|---:|---|
| 保留回溯重复 | [8, 8, 18] | 0.862134 | 0.764825 | 第 4 帧 |
| 按回溯索引去重 | [8, 18] | 0.793517 | 0.821103 | 第 8 帧 |

本轮把回溯重复引起的权重变化与 v546 的时钟换算、v547 的选峰变化分开。去重对照只说明排序可由计数规则改变。真实语音中重复起音的频率、其语义及去重对协调的影响仍未知。未读音频、语料或动作，未运行原评分器、模型或训练。研究主机与研究数据传输均为零。讨论 v5 的三条 REGRESSION_STOP、全部收益与退化、自然度、历史 producer 认证和原 neural 最终 RNG/flags 边界保留。

唯一下一步为 C010_IAT_BEAT_WRIST_MINIMA_MICROJITTER_CONTROL。用固定端点的一维腕部旋转对照，核验微小速度扰动能否增加严格局部极小值，并检查这种额外节拍能否被原有单向分数发现。

[两种权重的四个分数](../../logs/c010_IAT_beat_rms_backtrack_multiplicity_control_JSON_20261111_v1/beat_rms_backtrack_multiplicity_controls.csv) · [原始源码与逐项回溯](../../logs/c010_IAT_beat_rms_backtrack_multiplicity_control_JSON_20261111_v1/iat_beat_rms_backtrack_multiplicity_control.json) · [唯一下一步](../../logs/c010_IAT_beat_rms_backtrack_multiplicity_control_JSON_20261111_v1/next_single_unit.json)
