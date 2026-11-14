# C-010：GestSync原三项的完成结果与时间轴修复

2026-11-02。接续[原生准备](2026-11-02-c010-gestsync-native-role-preparation.md)。本次隔离执行固定三例、原权重、原RGB/音频特征和错位评分公式；未训练或运行DiffSHEG。**COMPLETE_NATIVE_NECESSARY_CHECK_FAILED**

| 样例 | 官方错位/帧 | 预测/帧 | 有符号误差/帧 | 事前必要检查 |
|---|---:|---:|---:|---|
| sync_sample_1 | +0 | +0 | +0 | 通过 |
| sync_sample_2 | +25 | +35 | +10 | 未通过 |
| sync_sample_3 | -15 | -15 | +0 | 通过 |

![原三例全部错位分数曲线](../../logs/c010_gestsync_native_role_20261102/complete_readback_v2/native_lag_curves_v2.png)

必要检查仍为误差不超过5帧且非零错位方向正确；不是原项目新增质量阈值。全部曲线、最高/次高差、并列数均保留，不把logit当概率或自然度。

## 实际停止和续接

初次执行在第一例完成0帧预测后，于第二例预处理后的帧数检查处停止：原163帧只剩162帧。57.141秒的原owner、失败栈和唯一已完成预测均保留，未将这次技术失败写作模型质量失败。第三例当时尚未运行。

保存视频的CPU匹配最符合原第二例第52帧被省略；单凭匹配不能认证首次检测结果。源码会把人物不处于检测索引0的帧从写入列表中删除，因而可能压缩视频时间轴。独立技术续接只将最终裁剪写入循环改成全部原始帧，裁剪框仍按原检测结果取全局范围；不放宽帧数检查，不用GT或评分调框。同时保存逐帧检测输出和编码中间件。续接检测中原过滤规则会省略的帧为`{"sync_sample_2": [52], "sync_sample_3": []}`，原第一次未保存检测输出的边界仍保留。

只续接第二、三例；第一例直接复用，三个GestSync判断各仅完成一次。第二例的人物检测因首次未保留原框而额外处理163帧，预算在续接前单列，没有隐藏为原总调用数。两个owner都有单次超时、内存、调用上限和Job关闭，未创建后台重试或训练队列。

## 验证与资源

GitHub/HF模型版本和权重SHA同准备记录。运行依赖隔离在日志目录；项目分发包版本清单前后相同。初始两次CPU导入缺resampy/attrs，补齐后第三次成功，均0模型。原音频仅显式设置旧STFT的return_complex=False。流式窗口适配对原函数11个窗逐值一致，模型按batch2运行，不声称与原batch12逐浮点位相同。

实际累计计数为`{"detector_request": 675, "detector_model_forward": 679, "landmark_graph_process": 512, "video_tower": 221, "audio_tower": 220, "score_head": 3}`。MediaPipe统计的是graph.process调用，未枚举内部所有神经节点；YOLO根前向含warmup。两塔与评分头分开统计，没有把三例称为三次神经前向。两次账本分别连续编号并独立读回；saved curve的argmax、误差和并列数另行核对，无新模型调用。

owner时间依次为57.141/66.875秒，Job峰值RSS依次为2.648/2.558 GiB。v2 GPU峰值allocated/reserved为0.590/0.803 GiB；v1异常退出前未持久化GPU峰值，不用v2值替代。v2加载后/完成后GestSync状态摘要相同；未执行优化器或参数更新。两owner关闭前剩余成员为[[], []]，退出后GPU读数`NVIDIA GeForce RTX 4070 SUPER, 1101 MiB, 12282 MiB`。

## 结论范围与下一步

原三项必要检查未通过；该固定设置收束，不调参、扩例或改网格追求通过。 该输入路径包含明确披露的保时间轴修复，并非未经修改的原CLI复跑。三条公开样例不构成总体准确率、跨人物泛化、BEAT渲染迁移或感知质量认证。

同步关系不能决定正确动作幅度、手腕位置、姿态或高频抖动。当前结果不准入自动平移动作、同步reward、删损失或训练；原幅度/姿态/段内抖动联合门和旧STOP保持。若此角色值得继续，下一问题只能是其在固定渲染输入上的时间错位敏感性及嘴部信息隔离；当前尚未运行该迁移，不重复官方三例、调原网格或扩模型。

[原冻结计划](../../logs/c010_gestsync_native_role_20261102/execution_v1/execution_plan_v1.json) · [技术续接范围](../../logs/c010_gestsync_native_role_20261102/execution_v2/execution_plan_v1.json) · [完整独立读回](../../logs/c010_gestsync_native_role_20261102/complete_readback_v2/analysis_v2.json) · [最终交接](../../logs/c010_gestsync_native_role_20261102/complete_readback_v2/final_handoff_v2.json)。0训练、0DiffSHEG动作/标签/权重读取、0DiffSHEG新评分；默认推理与旧文件保留。
