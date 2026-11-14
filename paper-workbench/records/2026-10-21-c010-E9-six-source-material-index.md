# C-010：六源配对诊断材料总清单

**六个固定片段、四位说话人的12题原配／交换对照及12份同规格无损母版已齐备。以下是统一入口；本轮仅复用已有PNG补首源母版和CPU读回，没有新增人物渲染、模型调用、GPU或训练。**

播放副本为原速有声MP4，便于查看；FFV1/PCM母版用于逐像素和原音频核验。E1/E2是表情锚点，每题左右表情相同，动作分别来自两种子；“原配A/B”直接标明对应位置，因此这里仍是开发诊断版，不是参与者盲评版。

| 顺序 | 固定片段 | 说话人 | 两题原速MP4 | 配对无损母版 | 幅度 / GT | 左 / 右手加速度 / GT |
| --- | --- | --- | --- | --- | ---: | ---: |
| 1 | Wayne22 | Wayne | [E1·原配A](../../logs/c010_E9_Wayne22_pair_preview_20261021/Wayne22_original_vs_swapped_4s_v1.mp4) / [E2·原配B](../../logs/c010_E9_Wayne22_E2_pair_preview_20261021/Wayne22_E2_swapped_vs_original_4s_v1.mp4) | [E1](../../logs/c010_E9_six_source_material_delivery_20261021/anchor_E1/Wayne22_E1_pairing_lossless_v1.mkv) / [E2](../../logs/c010_E9_six_source_material_delivery_20261021/anchor_E2/Wayne22_E2_pairing_lossless_v1.mkv) | 1.011 | 4.59 / 3.92 |
| 2 | Scott101 | Scott | [E1·原配B](../../logs/c010_E9_Scott101_two_anchor_20261021/anchor_E1/Scott101_anchor_E1_view_v1.mp4) / [E2·原配A](../../logs/c010_E9_Scott101_two_anchor_20261021/anchor_E2/Scott101_anchor_E2_view_v1.mp4) | [E1](../../logs/c010_E9_Scott101_two_anchor_20261021/anchor_E1/Scott101_anchor_E1_lossless_v1.mkv) / [E2](../../logs/c010_E9_Scott101_two_anchor_20261021/anchor_E2/Scott101_anchor_E2_lossless_v1.mkv) | 0.420 | 4.06 / 4.94 |
| 3 | Solomon57 | Solomon | [E1·原配A](../../logs/c010_E9_Solomon57_two_anchor_20261021/anchor_E1/Solomon57_anchor_E1_view_v1.mp4) / [E2·原配B](../../logs/c010_E9_Solomon57_two_anchor_20261021/anchor_E2/Solomon57_anchor_E2_view_v1.mp4) | [E1](../../logs/c010_E9_Solomon57_two_anchor_20261021/anchor_E1/Solomon57_anchor_E1_lossless_v1.mkv) / [E2](../../logs/c010_E9_Solomon57_two_anchor_20261021/anchor_E2/Solomon57_anchor_E2_lossless_v1.mkv) | 0.691 | 2.09 / 1.73 |
| 4 | Lawrence6 | Lawrence | [E1·原配B](../../logs/c010_E9_Lawrence6_two_anchor_20261021/anchor_E1/Lawrence6_anchor_E1_view_v1.mp4) / [E2·原配A](../../logs/c010_E9_Lawrence6_two_anchor_20261021/anchor_E2/Lawrence6_anchor_E2_view_v1.mp4) | [E1](../../logs/c010_E9_Lawrence6_two_anchor_20261021/anchor_E1/Lawrence6_anchor_E1_lossless_v1.mkv) / [E2](../../logs/c010_E9_Lawrence6_two_anchor_20261021/anchor_E2/Lawrence6_anchor_E2_lossless_v1.mkv) | 1.004 | 2.26 / 1.83 |
| 5 | Scott26 | Scott | [E1·原配A](../../logs/c010_E9_Scott26_two_anchor_20261021/anchor_E1/Scott26_anchor_E1_view_v1.mp4) / [E2·原配B](../../logs/c010_E9_Scott26_two_anchor_20261021/anchor_E2/Scott26_anchor_E2_view_v1.mp4) | [E1](../../logs/c010_E9_Scott26_two_anchor_20261021/anchor_E1/Scott26_anchor_E1_lossless_v1.mkv) / [E2](../../logs/c010_E9_Scott26_two_anchor_20261021/anchor_E2/Scott26_anchor_E2_lossless_v1.mkv) | 0.976 | 2.47 / 2.10 |
| 6 | Lawrence108 | Lawrence | [E1·原配B](../../logs/c010_E9_Lawrence108_two_anchor_20261021/anchor_E1/Lawrence108_anchor_E1_view_v1.mp4) / [E2·原配A](../../logs/c010_E9_Lawrence108_two_anchor_20261021/anchor_E2/Lawrence108_anchor_E2_view_v1.mp4) | [E1](../../logs/c010_E9_Lawrence108_two_anchor_20261021/anchor_E1/Lawrence108_anchor_E1_lossless_v1.mkv) / [E2](../../logs/c010_E9_Lawrence108_two_anchor_20261021/anchor_E2/Lawrence108_anchor_E2_lossless_v1.mkv) | 1.457 | 2.98 / 3.15 |

表中数值来自此前已冻结的同段原骨架诊断，未用新渲染重新估计。Scott101与Solomon57的低幅度、Lawrence108的高幅度以及全六源的残余抖动均保留，没有筛掉片段、平滑、改速或调整幅度。

## 完成了什么

统一材料为身体480×600与脸部480×480原生图组成的1920×800画面，每题60帧、15fps、原速4秒，第100–159帧。六源共2880张原始PNG、720个配对母版帧；所有源共用场景、相机、显示映射、灯光和渲染种子。根腿固定、灰色诊断人物、低采样、表情限幅以及手部／头部姿态的显示限制保留。

每源四个E/G组合各出现一次；原配与交换使用的原表情、显示表情和身体旋转组件及次数完全相同。12题原配位置A侧6题、B侧6题。六源跨锚点同侧头部和双手轨迹共36项最大读回误差均为0。像素边际不要求相同，手势组件包含头、躯干、手臂、手和手指，头姿与遮挡会改变脸部像素。

本轮补齐Wayne22两份身体＋脸部配对FFV1/bgr0、PCM_s16le母版。120个整帧本轮逐帧解码，RGB与拼版输入完全相同，原128000字节PCM也相同；第1/30/60帧与旧视频保存的拼版图逐像素一致。此前的两份“固定同一手势、仅更换表情”的脸部无损对照是另一用途，继续保留。

其余600个母版帧已在各源先前完整解码核验，本轮重算媒体SHA、全部原图SHA并复核相应逐帧RGB/PCM凭证；没有把本轮工作称为重新解码了全部720个母版帧。六源12份MP4音轨本轮均重新解码，每源的两份解码AAC逐字节相同；AAC含填充64512点，原PCM为64000点，两者不称无损等同。六个原PCM裁片均与原始WAV指定区间逐字节相同。

两幅新母版解码第30帧本轮已查看：身体、头部、标签和原配侧可核对。先前七份视觉记录及其中图像SHA也已复核，沿用已有全帧表检查；本轮没有宣称重新人工查看了全部六源2880张图或完整动态观看、听感、口型同步验收。

## 这与主线的关系

材料使C-010“保持组件边际不变，只改变表情与动作的配对关系”成为可实际比较、可复核的对照。**材料齐备不代表协调收益已经成立。** 当前仍没有可读性、自然度或协调偏好评分，也没有新的训练效果结论；旧E9未验收和E580/E583的PILOT_NOT_PROMISING保持。

样本是6个固定开发片段、4位说话人。Scott与Lawrence各有两个片段，后续须按片段／说话人层级处理；60帧、两种子、12题和24组合都不能当成新增独立说话人或独立实验样本。

当前剩余的实质问题是：相同动作下的表情差异是否足够明显，头姿／遮挡变化是否混淆比较，MP4压缩是否改变了细微表情信号。下一项仅做CPU固定区域图像响应与编码残差复核：沿用Wayne22已使用的三个固定区域和全部60帧，覆盖全部六源，不挑片段、不追踪裁剪，不以像素指标代替人类可读性或协调性结论。

## 核验入口

- [六源12题媒体及组件总清单／完整读回](../../logs/c010_E9_six_source_material_delivery_20261021/six_source_manifest_and_readback_v1.json)
- [本轮CPU执行计划](../../logs/c010_E9_six_source_material_delivery_20261021/execution_plan_v1.json)
- [新母版视觉检查与先前记录边界](../../logs/c010_E9_six_source_material_delivery_20261021/agent_visual_review_v1.json)
- [下一项固定区域CPU复核计划：尚未执行](../../logs/c010_E9_six_source_material_delivery_20261021/next_CPU_signal_audit_plan_v1.json)

本轮两份母版编码约12.6秒，总审计3.30秒；3056个输入／媒体绑定复核通过，所有相关渲染、编码及解码进程身份均已确认退出。论文正文、实验正文和原48题预试协议SHA保持。
