# C-010 v546 · BEAT 存档实现的音频时间换算

更新于 2026-11-12。**在核验的 wave16k 配置及 librosa 0.8.0 默认值下，作者存档实现把音频起音时间乘以 320/441，较 16 kHz 时钟提前约 27.44% 的片内相对时间。** 这是固定源码和输入时钟条件下的结果。历史发布表格的实际数据与软件环境仍未认证。

CaMN 配置选择 beat 数据集与 wave16k。默认音频采样率为 16,000 Hz，动作采样率为 15 fps。加载器读取已缓存的 NPY 波形，以 audio_fps 确定切片，取回缓存时仅转换为张量。测试器把该波形交给 load_audio 的数组路径，路径使用默认 sr_audio=16000，没有加载或重采样步骤。缓存的实际物理采样率未通过文件核验。 [CaMN 配置](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/configs/camn_beat_4english_15_141.yaml#L11-L16) · [采样率默认值](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/utils/config.py#L74-L80) · [加载与切片](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/dataloaders/beat.py#L331-L357) · [缓存读出](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/dataloaders/beat.py#L407-L425) · [作者测试调用](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/test.py#L200-L215)

依赖声明固定 librosa 0.8.0。起音强度计算接收输入采样率，谱图 hop 为 512 样本。RMS 回溯使用另一路 STFT，其默认窗长 2048、hop 512。回溯得到的仍是帧索引。评分把它传给 frames_to_time，未传采样率与 hop，故使用 22,050 Hz 和 512 样本。右腕事件按帧索引除以 pose_fps。源码的 onset_detect 调用也省略 sr，其选峰影响留给下一检验。 [作者起音路径](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/utils/metric.py#L58-L72) · [作者评分路径](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/utils/metric.py#L143-L175) · [版本声明](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/requirements.txt#L1-L3) · [librosa 起音谱图](https://github.com/librosa/librosa/blob/f76aeee5d018fc36d3aa3e4d4e9ad7851755cefb/librosa/onset.py#L418-L430) · [STFT 默认值](https://github.com/librosa/librosa/blob/f76aeee5d018fc36d3aa3e4d4e9ad7851755cefb/librosa/core/spectrum.py#L199-L206) · [转秒默认值](https://github.com/librosa/librosa/blob/f76aeee5d018fc36d3aa3e4d4e9ad7851755cefb/librosa/core/convert.py#L148-L188)

令 n 为回溯后的音频帧索引。输入时钟为 512n/16000 秒，默认换算为 512n/22050 秒。时差按片内相对坐标计算，等于 −121/441 乘输入时钟的时间。本轮固定 4 秒的解析支撑，每行独立给一个音频事件与一个右腕事件，σ=0.3 秒，未进行起音检测或运行评分器。精确分数指数和时间分数见逐项表。

| 音频索引 | 腕部帧 | 输入时钟秒 | 默认时钟秒 | 默认减输入秒 | 显式 16 kHz 分数 | 默认分数 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.000000 | 0.000000 | +0.000000 | 1.000000 | 1.000000 |
| 25 | 12 | 0.800000 | 0.580499 | -0.219501 | 1.000000 | 0.765160 |
| 50 | 24 | 1.600000 | 1.160998 | -0.439002 | 1.000000 | 0.342774 |
| 75 | 36 | 2.400000 | 1.741497 | -0.658503 | 1.000000 | 0.089902 |
| 100 | 48 | 3.200000 | 2.321995 | -0.878005 | 1.000000 | 0.013805 |
| 100 | 35 | 3.200000 | 2.321995 | -0.878005 | 0.015408 | 0.999286 |

在音频索引 100 的对照中，正确配对的右腕位于第 48 帧。默认时钟使其分数降至 0.013805，提前到第 35 帧的腕部事件却得到 0.999286。显式按 16 kHz 换算时，两者顺序相反。该排序反例给出了时间换算错误能怎样影响评分。真实片段的起音位置、协调和自然度仍未知。讨论 v5 的全部代价、三条 REGRESSION_STOP、历史 producer 认证及原 neural 最终 RNG/flags 边界保留。未读取语料、音频或动作，研究主机、模型、训练、研究数据传输均为零。

唯一下一步为 C010_IAT_BEAT_ONSET_PICKING_CLOCK_CONTROL。固定同一个起音包络和 hop，检验省略 sr 是否还会改变选中的事件集合。

[精确时钟与评分控制](../../logs/c010_IAT_beat_audio_clock_scale_audit_JSON_20261111_v1/beat_audio_clock_controls.csv) · [原始源码绑定](../../logs/c010_IAT_beat_audio_clock_scale_audit_JSON_20261111_v1/iat_beat_audio_clock_scale_audit.json) · [唯一下一步](../../logs/c010_IAT_beat_audio_clock_scale_audit_JSON_20261111_v1/next_single_unit.json)
