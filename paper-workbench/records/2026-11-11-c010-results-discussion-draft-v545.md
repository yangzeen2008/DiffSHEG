# C-010 v545 · BeatAlign 对时间偏移与额外事件的反应

更新于 2026-11-12。**BEAT 补充材料与作者存档代码的最近邻方向相反。固定的 0.2 秒偏移在两种方向下都使分数从 1 降至 0.800737。在各自被查询的参考集合中加入未匹配事件，分数仍可为 1。**

BEAT ECCV 正文 §6.3 以节拍相似度描述该指标。补充材料附录 D 式 (3) 对每个动作事件，在音频集合中取最近事件，将时差平方按 exp(−d²/2σ²) 转换后对动作事件取均值。原文报告 σ=0.3，并说明随帧率校准。解析对照在秒坐标上取 σ=0.3。附录还描述音频 RMS onset 和动作速度局部极小值。作者在 100 个手势片段的平移检验中报告单向 83%、双向 71%、非指数 59%，这些是其原检验口径的结果。 [ECCV 正文](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670605.pdf#page=13) · [补充材料附录 D](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670605-supp.pdf#page=9)

作者 BEAT 代码历史提交 81adc1cc 的实际路径取右腕速度极小值及用 RMS 回溯的音频起音。GAHR 遍历第二个参数，并在第一个参数中找最近邻。调用把音频作为第二个参数，因此按音频事件平均，参考集合是右腕动作事件。test.py 设置 σ=0.3、极小值 order=2，随后按 test loader 迭代项平均各次对齐分数。这里核验的是固定代码版本，论文表格实际调用的实现未认证。 [作者评分源码](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/utils/metric.py#L143-L175) · [初始化](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/test.py#L70-L76) · [作者测试调用](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/test.py#L200-L215)

事件输入固定为 0.5、1.5、2.5 秒。偏移只移动音频事件。额外事件为 0、1、2、3 秒，分别只加在一侧。一对一 F1 对绝对时差不超过 0.1 秒的事件求最大配对数，再除以两侧事件总数并乘 2。它用于本解析对照。偏移分数为 exp(−2/9)，惩罚额外事件的一向分数为 (3+4exp(−25/18))/7。

| 控制 | 论文动作→音频 | 代码音频→动作 | 一对一 F1 |
|---|---:|---:|---:|
| 匹配 | 1.000000 | 1.000000 | 1 |
| 音频整体延迟 0.2 s | 0.800737 | 0.800737 | 0 |
| 保留匹配并加 4 个音频事件 | 1.000000 | 0.571058 | 3/5 |
| 保留匹配并加 4 个动作事件 | 0.571058 | 1.000000 | 3/5 |

这个反例界定了指标可见的错误。满分约束每个查询事件附近有参考事件，参考集合中没有被选中的额外事件可以保持不可见。代码口径尤其可能漏掉额外动作节拍，论文口径可漏掉未覆盖的音频节拍。对比固定偏移、双侧未匹配数可检验两个盲点。真实语音的手势对应关系、自然度、表情或语义协调仍需观测。本轮没有读取语料、音频或动作，也没有执行原评分器、模型、训练或研究主机任务。讨论 v5 的三条 REGRESSION_STOP、全部收益与退化、历史 producer 认证和原 neural 最终 RNG/flags 边界保留。

唯一下一步为 C010_IAT_BEAT_AUDIO_CLOCK_SCALE_AUDIT。沿同一作者代码追踪 wave16k 音频事件从帧索引到秒的时钟，并核验库版本默认参数会否给固定事件带来系统性时差。

[4 个事件控制](../../logs/c010_IAT_beat_alignment_false_event_control_JSON_20261111_v1/beat_alignment_event_controls.csv) · [原始来源与数值](../../logs/c010_IAT_beat_alignment_false_event_control_JSON_20261111_v1/iat_beat_alignment_false_event_control.json) · [唯一下一步](../../logs/c010_IAT_beat_alignment_false_event_control_JSON_20261111_v1/next_single_unit.json)
