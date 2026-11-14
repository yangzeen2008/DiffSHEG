# C-010 v547 · 省略采样率会改变 BEAT 的起音选峰

更新于 2026-11-12。**固定同一 22 点起音包络与 512 样本 hop，只改变传给 librosa 0.8.0 的采样率，16 kHz 选中索引 [10, 11]，存档代码的 22.05 kHz 默认值只选中 [10]。** 两个索引都是 RMS 回溯前的原始选峰。这是包络上选峰规则的区别，与 v546 已核验的起音索引转秒错误各自成立。

作者的 load_audio 用输入采样率计算起音包络，随后将包络交给 onset_detect 时省略 sr。librosa 0.8.0 在接收预计算包络时仍用 sr 设置选峰参数。先减去包络最小值，全零提前返回，其余除以最大值。冻结相邻峰包络的索引 10、11 分别为 1、4/5，其余为零，归一化前后相同。 [作者起音路径](https://github.com/haiyangliu0/character-policy/blob/81adc1cc2d37bfc446f16c608a10de43b5671357/utils/metric.py#L58-L72) · [librosa 默认参数](https://github.com/librosa/librosa/blob/f76aeee5d018fc36d3aa3e4d4e9ad7851755cefb/librosa/onset.py#L28-L37) · [参数计算与归一化](https://github.com/librosa/librosa/blob/f76aeee5d018fc36d3aa3e4d4e9ad7851755cefb/librosa/onset.py#L142-L162)

| 选峰采样率 Hz | pre_max | post_max | pre_avg | post_avg | wait |
|---:|---:|---:|---:|---:|---:|
| 16000 | 0 | 1 | 3 | 4 | 0 |
| 22050 | 1 | 1 | 4 | 5 | 1 |

选峰要求当前值等于最大值窗的最大值，且不少于均值窗均值加 7/100。随后按索引升序处理候选，和上一个已选索引之差必须严格大于 wait。窗按半开区间计算并在边界截断。索引 11 在两个采样率下都通过均值门，均值分别为 9/35 和 1/5。在 22.05 kHz 下，最大值窗包含索引 10 的较大值，且与上一个已选峰间距 1 未超过 wait=1，两条规则各自就足以排除它。 [librosa peak_pick 谓词与实现](https://github.com/librosa/librosa/blob/f76aeee5d018fc36d3aa3e4d4e9ad7851755cefb/librosa/util/utils.py#L1048-L1207)

| 控制 | 显式 16 kHz | 默认 22.05 kHz |
|---|---|---|
| 索引 10 和 11 的相邻峰 | [10, 11] | [10] |
| 仅索引 10 有峰 | [10] | [10] |
| 全零 | [] | [] |

本轮按源码用精确有理数复核每个位置的谓词。结果证明选峰事件数可以因默认值改变。真实音频出现的频率、后续 RMS 回溯如何移动这些事件、自然度和语音协调仍未知。没有导入 librosa，未执行评分器，未读取音频、语料或动作轨迹。研究主机、模型、训练和研究数据传输均为零。讨论 v5 的全部收益、退化、三条 REGRESSION_STOP 和历史 producer 及原 neural 最终 RNG/flags 边界保留。

唯一下一步为 C010_IAT_BEAT_RMS_BACKTRACK_MULTIPLICITY_CONTROL。固定正确音频时钟，检验两个原始起音回溯到同一 RMS 极小值时，保留重复事件是否会改变对齐评分的排序。

[全部逐索引判定](../../logs/c010_IAT_beat_onset_picking_clock_control_JSON_20261111_v1/beat_onset_picking_clock_controls.csv) · [来源和结果](../../logs/c010_IAT_beat_onset_picking_clock_control_JSON_20261111_v1/iat_beat_onset_picking_clock_control.json) · [唯一下一步](../../logs/c010_IAT_beat_onset_picking_clock_control_JSON_20261111_v1/next_single_unit.json)
