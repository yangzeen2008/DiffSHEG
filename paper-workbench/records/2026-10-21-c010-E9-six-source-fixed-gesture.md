# C-010：六源同动作双表情原速对照

**六源12组同动作双表情对照已齐备：复用Wayne22两组，补其余五源十组。12份无损母版720个整帧RGB、1440个原生脸部窗口及原PCM音频全部重新解码核验一致；没有新增渲染或模型调用。**

每组左右共用一段随时间变化的动作和头姿，左E1、右E2，只换表情；不是把人物动作冻结。每份保持原生480×480脸部视图、15fps、60帧、原速4秒和相同音频。脸部视图仍包含肩、手和背景，既有抖动、遮挡、少动、表情限幅与灰色人物限制均保留。

## 12组对照入口

| 片段 | 说话人 | 同动作双表情播放副本 | FFV1/PCM无损母版 |
| --- | --- | --- | --- |
| Wayne22 | Wayne | [G1原速MP4](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/Wayne22_G1_E1_vs_E2_view_v1.mp4) / [G2原速MP4](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/Wayne22_G2_E1_vs_E2_view_v1.mp4) | [G1母版](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/Wayne22_G1_E1_vs_E2_lossless_v1.mkv) / [G2母版](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/Wayne22_G2_E1_vs_E2_lossless_v1.mkv) |
| Scott101 | Scott | [G1原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Scott101_G1_E1_vs_E2_view_v1.mp4) / [G2原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Scott101_G2_E1_vs_E2_view_v1.mp4) | [G1母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Scott101_G1_E1_vs_E2_lossless_v1.mkv) / [G2母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Scott101_G2_E1_vs_E2_lossless_v1.mkv) |
| Solomon57 | Solomon | [G1原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Solomon57_G1_E1_vs_E2_view_v1.mp4) / [G2原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Solomon57_G2_E1_vs_E2_view_v1.mp4) | [G1母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Solomon57_G1_E1_vs_E2_lossless_v1.mkv) / [G2母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Solomon57_G2_E1_vs_E2_lossless_v1.mkv) |
| Lawrence6 | Lawrence | [G1原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Lawrence6_G1_E1_vs_E2_view_v1.mp4) / [G2原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Lawrence6_G2_E1_vs_E2_view_v1.mp4) | [G1母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Lawrence6_G1_E1_vs_E2_lossless_v1.mkv) / [G2母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Lawrence6_G2_E1_vs_E2_lossless_v1.mkv) |
| Scott26 | Scott | [G1原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Scott26_G1_E1_vs_E2_view_v1.mp4) / [G2原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Scott26_G2_E1_vs_E2_view_v1.mp4) | [G1母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Scott26_G1_E1_vs_E2_lossless_v1.mkv) / [G2母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Scott26_G2_E1_vs_E2_lossless_v1.mkv) |
| Lawrence108 | Lawrence | [G1原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Lawrence108_G1_E1_vs_E2_view_v1.mp4) / [G2原速MP4](../../logs/c010_E9_six_source_fixed_gesture_20261021/Lawrence108_G2_E1_vs_E2_view_v1.mp4) | [G1母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Lawrence108_G1_E1_vs_E2_lossless_v1.mkv) / [G2母版](../../logs/c010_E9_six_source_fixed_gesture_20261021/Lawrence108_G2_E1_vs_E2_lossless_v1.mkv) |

G1/G2依据真实种子144123/244123，不依据原视频左右位置。奇数源的原A/B顺序相反，跨锚点取同一动作种子。原六源配对视频仍在[原配／交换材料总入口](2026-10-21-c010-E9-six-source-material-index.md)；本页隔离表情差异，用途不同。

## 数值检查

下表为固定近脸256×256矩形，在两个G及全部60帧上汇总的RGB8均方根。母版表情差分残差与单图编码误差全六源均为0，原图表情差分与此前六源审计一致。

| 片段 | 原图表情RMS | 新MP4表情RMS | 新MP4差分残差RMS | 旧拼版CRF18残差RMS | 数值残差降幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wayne22 | 3.553 | 3.670 | 1.093 | 1.452 | 24.7% |
| Scott101 | 3.284 | 3.427 | 1.168 | 1.569 | 25.6% |
| Solomon57 | 2.528 | 2.716 | 1.113 | 1.492 | 25.4% |
| Lawrence6 | 1.837 | 2.078 | 1.087 | 1.456 | 25.3% |
| Scott26 | 3.091 | 3.247 | 1.175 | 1.576 | 25.4% |
| Lawrence108 | 1.689 | 1.967 | 1.104 | 1.488 | 25.8% |

六源新播放副本的近脸差分残差约1.09–1.18，旧拼版为1.45–1.58，数值下降约25%–26%。**布局和CRF同时改变，不能把全部降幅归因于CRF；这也不是模型质量提升或人类可见性证明。** 播放副本仍是H.264/yuv420p与AAC有损编码，不能按无损母版使用。编码残差与原图表情RMS比值不表示丢失信息的比例。

| 说话人 | 片段数 | 近脸原图表情RMS | 新MP4近脸差分残差RMS |
| --- | ---: | ---: | ---: |
| Wayne | 1 | 3.553 | 1.093 |
| Scott | 2 | 3.189 | 1.172 |
| Solomon | 1 | 2.528 | 1.113 |
| Lawrence | 2 | 1.764 | 1.096 |

同说话人的片段先按平方RMS等权后开方，再做四位说话人等权汇总。详细片段等权与说话人等权值保存在CPU读回凭证；无显著性检验，不能将60帧、两种子或多个观看者当成新增独立源。

## 静态检查范围

![G1六源固定第1/30/60帧](../../logs/c010_E9_six_source_fixed_gesture_20261021/all6_G1_fixed_frames_1_30_60_v1.png)

![G2六源固定第1/30/60帧](../../logs/c010_E9_six_source_fixed_gesture_20261021/all6_G2_fixed_frames_1_30_60_v1.png)

两张表本轮已实际查看：六源行、G1/G2和第1/30/60帧齐备；同一时刻两侧头姿、手部位置对应，眼口形态有局部差别，遮挡与弱变化保留。表中缩略图只用于静态接线检查，媒体里的脸图未缩放；另存了12张960×560解码第30帧。这里没有完整动态观看、听感、口型同步或人类可读性验收，也没有协调偏好评分。

## 执行和证据

本轮新增10份FFV1/bgr0+PCM_s16le母版与10份CRF12/AAC MP4，复用Wayne22已有两份母版和两份副本，并对全部12组重新做完整解码。母版720整帧SHA与拼版输入一致，另外逐帧从当前PNG重拼再次比较，1440个原生窗口完全相同。全部12份母版音轨与原64000点16kHz单声道PCM逐字节相同；每源两G的AAC解码彼此一致，但含尾填充64512点，不称与原PCM相同。24份媒体均60帧、15fps、4秒，声画起点为0。

总执行88.33秒，父进程与活动子进程峰值合计229.5MiB；92个探测、编码及解码子进程均退出回收，原图、原媒体和受保护文件SHA复核保持。2880条逐帧数值组合键唯一，片段RMS重新聚合、Wayne22旧同动作结果全部指标回归均通过。

论文正文、实验正文、原48题预试协议以及旧E9未验收状态保持；E580/E583仍为PILOT_NOT_PROMISING。当前只确认对照材料与显示读回完整，没有训练改进或C-010协调收益结论。

## 唯一下一项

CPU准备24题中性可读性预试包：覆盖全部六源与两G，每对一题真实E1/E2差异、一题相同表情控制，去掉源名、种子、E/G与原配标签，只保留A/B及不透露条件的题号。不同表情左右位置与相同控制的E1/E2各半，固定乱序；计分先按片段再按说话人，单独报告相同题识别率、不同题识别率与无法判断，不能只报容易得到的总体比例。

本轮仅固定内部计划，尚未生成中性媒体或界面，也没有启动招募、邀请、提交或评分。不替代原48题协调协议，不把“表情有差别”当作“配对更协调”；不设未经依据的人类可见性通过阈值。

- [完整媒体与全帧数值读回](../../logs/c010_E9_six_source_fixed_gesture_20261021/result_v1.json)
- [真实数据重聚合、片段/说话人汇总与SHA复核](../../logs/c010_E9_six_source_fixed_gesture_20261021/CPU_delivery_readback_v1.json)
- [静态图检查凭证](../../logs/c010_E9_six_source_fixed_gesture_20261021/agent_visual_review_v1.json)
- [CPU执行参数与所有输入](../../logs/c010_E9_six_source_fixed_gesture_20261021/execution_plan_v1.json)
- [进程退出与资源峰值](../../logs/c010_E9_six_source_fixed_gesture_20261021/process_exit_v1.json)
- [下一项内部CPU准备计划，尚未执行](../../logs/c010_E9_six_source_fixed_gesture_20261021/next_CPU_neutral_readability_package_plan_v1.json)
