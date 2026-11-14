# C-010：GestSync原三项同步验证结果

2026-11-02。接续[独立同步角色准备](2026-11-02-c010-gestsync-native-role-preparation.md)，固定原官方三例、原模型/音频参数、50帧聚合及5帧错位网格执行。**没有训练、DiffSHEG采样、旧动作/标签读取或真实动画质量评分。**

## 实际结果

状态：`TECHNICAL_STOP_PARTIAL_NOT_QUALITY_RESULT`。技术停止；仅报告已留下的部分结果，不给整体质量结论。

| 官方样例 | 标注错位/帧 | 预测错位/帧 | 有符号误差/帧 | 事前必要检查 |
|---|---:|---:|---:|---|
| sync_sample_1 | +0 | +0 | +0 | 通过 |

完整原始曲线、最高/次高差、最高并列数保存在[独立结果读回](../../logs/c010_gestsync_native_role_20261102/execution_v1/independent_result_readback_v1.json)，没有只留最优项、改变聚合长度、偏移网格、分辨率或重新选择样例。全曲线argmax与误差由标准库另行读回，不增加前向。



## 输入、兼容调整与实际调用

使用此前固定的GitHub `36a4759734ba592bcee3f6756f149817f21a9bb8`及作者HF `b118beb20fafb835ca62549dba9184cd7fa3d92a`。338009918字节RGB权重官方LFS SHA再次一致，严格加载state_dict；未把它替换为JEGAL。人物检测采用官方入口要求的YOLOv9c，其51794840字节来自Ultralytics固定发布链接；发布API未提供独立digest，本地SHA用于后续绑定，不冒称有独立官方SHA认证。

隔离依赖位于原日志目录runtime_deps，项目分发包版本清单前后相同。CPU导入先因resampy、后因attrs缺失停止，两个记录保留，补齐后第三次CPU导入成功；这些导入阶段均无模型构造或前向。

沿官方人物裁剪、可见性判断及MediaPipe脸部遮罩，并逐例检查CFR帧数；未保持时即技术STOP。本次第二例从163变为162帧，触发了该检查，尚未对第二例评分。新分批适配器在CPU对原函数11个窗逐值核对通过。双塔按原25帧窗口顺序、batch2执行，避免一次物化全部重叠窗；不声称与原batch12逐浮点位相同。旧音频STFT只显式增加return_complex=False；使用librosa0.9.2和原特征参数，未换音频定义。

实际计数：`{"detector_request": 386, "detector_model_forward": 388, "landmark_graph_process": 223, "video_tower": 100, "audio_tower": 99, "score_head": 1}`。计数区分YOLO请求、其根模型前向、MediaPipe图process、RGB塔、音频塔及评分线性头；MediaPipe内部各神经节点没有逐个计数，不能把图process数当所有内部前向总数。所有事件按种类连续编号保存于[调用账本](../../logs/c010_gestsync_native_role_20261102/execution_v1/model_calls_v1.jsonl)。没有把一次完整面板称为一次神经前向。

worker约57.141秒；owner约57.141秒，Job峰值RSS 2.648 GiB。GPU allocator峰值allocated/reserved为未记录/未记录 GiB。owner已退出，关闭Job前剩余成员为[]；GPU退出后读数：`NVIDIA GeForce RTX 4070 SUPER, 1101 MiB, 12282 MiB`。这是本任务进程关闭证据，不声称清空其它用户进程。

## 结论与下一步边界

保留技术失败，不将其当科学否证；本轮不自动重试或修改固定科学面板。

同步任务回答相对时间错位，不回答应有手腕位置、活动幅度、局部抖动或姿态。一个argmax总会给出候选点，原始曲线仍须随结果保留。三例不构成总体准确率、跨说话人泛化或渲染迁移认证。原幅度/姿态/抖动联合门及历史STOP全部保持，不晋级新修复、损失或训练。

[冻结执行计划](../../logs/c010_gestsync_native_role_20261102/execution_v1/execution_plan_v1.json) · [CPU流式适配与事前网格](../../logs/c010_gestsync_native_role_20261102/execution_v1/cpu_review_v1.json) · [owner回执](../../logs/c010_gestsync_native_role_20261102/execution_v1/owner_result_v1.json) · [最终交接](../../logs/c010_gestsync_native_role_20261102/execution_v1/final_handoff_v1.json)。没有自动重试或后续模型/训练队列。
