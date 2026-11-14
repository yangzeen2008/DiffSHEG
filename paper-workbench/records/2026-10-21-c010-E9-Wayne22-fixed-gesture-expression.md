# C-010：同一段动作下的E1/E2表情原速对照

**两组4秒对照已经交付。每组左右共用同一段随时间变化的手势、头部和身体动作，仅更换表情；不是把整段动作冻结。无损母版共120帧逐帧RGB、240个原始PNG窗口及两份PCM音频，全部逐字节核验一致。**

- 固定G1：[原速MP4对照](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/Wayne22_G1_E1_vs_E2_view_v1.mp4)、[无损RGB/PCM母版](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/Wayne22_G1_E1_vs_E2_lossless_v1.mkv)、[解码第30帧](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/G1_decoded_view_frame_030_v1.png)
- 固定G2：[原速MP4对照](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/Wayne22_G2_E1_vs_E2_view_v1.mp4)、[无损RGB/PCM母版](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/Wayne22_G2_E1_vs_E2_lossless_v1.mkv)、[解码第30帧](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/G2_decoded_view_frame_030_v1.png)

## 输入与显示保持

只复用既有Wayne22四组合的240张脸部PNG，没有Blender或网络计算。G1种子144123、G2种子244123；每组左侧E1/144123，右侧E2/244123。第100–159物理帧/60帧/15fps/4秒、同一64000点16kHz单声道音频保持，原生480×480脸部视图无缩放地排到960×560画布中，标签位于图片外。

脸部视图仍包含部分肩、手和背景；它不是重新渲染的头部特写。既有clip/eyeWide映射、低采样渲染、灰色诊断人物、根腿固定以及旧E9少动/残余抖动等限制均保留。没有放大动作、平滑、追踪裁剪或改速度。

## 实际媒体核验

FFV1/bgr0 Matroska母版直接保留RGB，音轨为原PCM。120个解码整帧SHA与拼版输入一致，240个脸部窗口与源PNG逐像素一致；两份母版解码音频均与原128000字节PCM相同。每份均60帧/15fps、容器4秒，声画0起点，完整流解码通过。

MP4播放副本使用H.264/yuv420p、CRF12和AAC；它仍然有损，不能称RGB或PCM无损。两份MP4实际AAC解码音轨彼此相同，含尾填充共64512点，与原64000点PCM的区别保留。

| 固定区域 | 原始表情差分RMS | 母版表情差分残差 | MP4表情差分RMS | MP4表情差分残差 |
| --- | ---: | ---: | ---: | ---: |
| 全脸视图480×480 | 1.907 | 0 | 2.094 | 0.927 |
| 固定近脸256×256 | 3.553 | 0 | 3.670 | 1.093 |

数值是显示RGB8差分，不是可读性或协调性。新MP4近脸残差约1.093，此前不同身体/脸部拼版CRF18为1.452；布局和CRF同时改变，不能将全部差异归因于CRF，也不宣称人看得更清楚。原始表情差分与上一轮读取的原PNG完全对应，没有用编码伪影代替模型输出。

两组各四张全帧表、各自完整分辨率的解码第30帧已查看：同一时间的两侧头姿/身体姿态一致，眼口形态存在局部变化，标签和帧序可核对。这里只接受图像完整和接线；未进行完整动态人类观看、听感、口型同步或配合偏好评分，当前不是参与者盲评版。

## 主线状态与下一项

首源Wayne22现在同时具有原配/交换两锚点视频、完整2×2组件控制、同手势表情隔离对照和无损媒体依据。它仍只是一源开发诊断，不能把两份手势、两个种子或60帧算成独立源，也没有证明C-010的协调收益。

下一按预先固定的六源顺序推进第二源Scott101的两锚点人物诊断，使用其原有源层级、输出和声音，保持共同视图及可核验编码。该源整体动作幅度约GT的0.42倍，少动和残余抖动必须保留，不因不利质量而跳过；先只处理这一源，不自动扩大其余四源或训练。

本轮编码6.31秒、核验9.52秒，所属编码/解码进程均已退出回收。无新增人物渲染、模型调用、GPU或训练。论文正文、旧48题协议、E9未验收状态及E580/E583的PILOT_NOT_PROMISING均保持。

- [全部原始输入与编码参数](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/execution_plan_v1.json)
- [逐帧RGB/PCM及播放副本数值核验](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/verification_receipt_v1.json)
- [视觉检查范围与限制](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/agent_visual_review_v1.json)
- [解码进程回收](../../logs/c010_E9_Wayne22_fixed_gesture_expression_20261021/verification_process_exit_v1.json)
