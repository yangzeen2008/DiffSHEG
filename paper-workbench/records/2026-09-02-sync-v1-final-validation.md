# R-2026-09-02-001：同步主模型全验证与边界盲评

- 日期：2026-09-02
- 状态：机器统计和视觉材料已完成；默认值等待去标签盲评确认
- 正式实验：`beat_FM_aa_x0_aligned_sync_v1`
- 数据/cache：`beat_4english_15_141_sync_v1`

> 2026-09-02 可视化复核：首版盲评视频错误地按旧
> `spine_neck_141` 顺序回写同步缓存的 141 维输出，导致旋转进入错误骨骼并呈现
> T-pose。首版视频已作废并原位重生成。同步缓存的真实布局为
> `beat_sync_v1_141_channels_v1`；修正后的 GT 与原始 `2_scott_0_90_90.bvh`
> 逐关节 SO(3) 最大误差小于 `0.0001°`。

## 训练与 checkpoint

正式训练已正常完成 500 epochs。Epoch 499 验证为：MSE `0.07974194`、
PCK `0.92597926`、SRGR `0.92034758`、Diversity `0.51976095`。

本地保存的 `pck_best.tar` 大小为 `1,870,626,686` bytes，SHA-256：

`0d1583893d35a2b570852f3fb1f4d94a0a31fd03ac96d4e658e2078e7f61670e`

## 全验证绑定

- validation 窗口：4,609；连续链：52。
- 推理：RK4 50 steps，`n_poses=34`，`overlap=24`，seed 1234。
- 候选：`fm_transition_blend=5/7`；两个候选独立顺序推理。
- GT、blend5、blend7 均保存 4,609 个 gesture、expression、audio 窗口。
- 两个候选的动作与表情重叠 RMS 均为 0；音频逐窗与 GT 一致。

## 全量结果

| 指标 | blend5 | blend7 | 解释 |
|---|---:|---:|---|
| rotation geodesic MSE (rad²) | 0.09354613 | 0.09361958 | blend7 仅高约 0.08% |
| rotation PCK @ 0.5 rad | 0.90622756 | 0.90596507 | 下降约 0.026 个百分点 |
| rotation error P95 | 39.670° | 39.719° | 基本一致 |
| velocity / GT | 0.9879 | 0.8442 | blend5 动态更接近 GT |
| acceleration / GT | 0.8514 | 0.6381 | blend7 更平滑 |
| jerk / GT | 0.7790 | 0.5810 | blend7 更平滑 |
| motion spread / GT | 0.7443 | 0.7413 | 基本一致 |
| arm boundary P99 | 25.30°/帧 | 18.93°/帧 | blend7 更安全 |
| arm boundary max | 173.11°/帧 | 64.05°/帧 | blend7 将最坏值降低约 63.0% |
| arm abnormal rate | 4.389e-4 | 3.566e-4 | blend7 降低约 18.7% |
| expression coefficient MSE | 0.009119 | 0.009656 | blend5 略优 |
| expression correlation | 0.8042 | 0.7925 | blend5 略优 |
| expression velocity / GT | 0.7684 | 0.6386 | blend7 表情也更平滑 |
| expression boundary abnormal rate | 4.303e-5 | 2.151e-5 | blend7 减半 |

按修正后的真实关节布局，窗口 1392/1447 的事件关节均为 `LArm`，而不是首版
统计误标的 `LHand`。blend5 在窗口 1392 为 `81.63°/帧`（GT `11.46`），
窗口 1447 为 `166.31°/帧`（GT `3.07`）。blend7 将窗口
1392 降至 `63.77°/帧`，并使窗口 1447 不再进入全量 Top-20 边界事件。
blend5 的全量最大事件实际位于窗口 423 的 `LArm1`，为 `173.11°/帧`；
blend7 的全量最大事件为 `64.05°/帧`。

## 去标签盲评材料

每个案例包含 12 个连续窗口，共 144 帧/9.6 秒；边界位于约 4.93 秒。
实时版保留原始音频，4 倍慢放版突出边界前后 43 帧。候选 A/B 使用 seed 1234
按案例独立随机化，两个候选使用相同颜色；公开 manifest 不含答案，答案单独保存在
`blind_review_answers.json`。

修正版导出使用与同步预处理完全相同的 141 个原始 BVH 通道。为避免原始片段的
根位移、骨盆旋转和未建模下半身运动造成“人物悬空晃动”的视觉干扰，盲评视频对
GT、blend5、blend7 统一采用落地可视化归一化：根位移、Hips 旋转及所有未预测
通道固定为各片段源起始帧，并以最低脚点绘制地面参考线。141 维中的其余模型输出
保持原值，导出器没有增加时间平滑；因此该处理只规范对比视角，不属于推理后处理，
也不能用于评价行走、重心转移或下半身生成质量。通道复核结果为：六个根通道和
下肢补全通道全程峰峰值均为 `0`，上半身预测通道仍保持运动。

- [窗口 1392 实时盲评](../../bvh_output/final_boundary_review/window_01392/blind_gt_a_b_fullspeed.mp4)
- [窗口 1392 边界 4 倍慢放](../../bvh_output/final_boundary_review/window_01392/blind_gt_a_b_boundary_slow4x.mp4)
- [窗口 1447 实时盲评](../../bvh_output/final_boundary_review/window_01447/blind_gt_a_b_fullspeed.mp4)
- [窗口 1447 边界 4 倍慢放](../../bvh_output/final_boundary_review/window_01447/blind_gt_a_b_boundary_slow4x.mp4)
- [公开盲评清单](../../bvh_output/final_boundary_review/blind_review_manifest.json)
- 答案：`bvh_output/final_boundary_review/blind_review_answers.json`（盲评前不打开）

## 当前决策边界

预注册协议的优先级是旋转安全、保真度、动态自然度。blend7 在几乎不损失旋转
保真度的前提下显著压低最坏手部边界，因此机器统计上的保守建议为 blend7；
blend5 的全局动态更接近 GT，因此仍需主观确认 blend7 的过平滑是否可感知、以及
两个边界案例中 A/B 哪个更自然。

### 视觉复核后的旋转安全候选

用户在落地版视频中确认两个预测都存在可见高频抖动与小臂快速旋转，因此原先只在
blend5/7 之间冻结默认值的流程暂停。SO(3) 复核确认这不是欧拉角分支或渲染假象：
窗口 1392 的 blend7/blend5 峰值分别为 `63.77/81.63°/帧`；窗口 1447 的
blend5 峰值为 `166.31°/帧`。重叠 RMS 仍为 0，异常主要出现在每个 10 帧自由
生成区末端，固定 5/7 帧释放无法覆盖最后 3 帧。

新增的候选安全层明确属于推理后处理，默认关闭，并且只作用于左右 Shoulder、Arm、
Arm1、Hand：先将真实 SO(3) 单帧速度限制到 `25°/帧`，再做一次强度 `0.35` 的
局部曲率抑制。两段有界结果如下：

| 案例 | 指标 | 原始 blend7 | 修复 blend7 |
|---|---|---:|---:|
| 1392 | 最大速度 | 63.77 | 24.96°/帧 |
| 1392 | jerk P99 | 17.84 | 9.72 |
| 1392 | rotation MSE | 0.123985 | 0.122047 |
| 1447 | 最大速度 | 21.48 | 18.87°/帧 |
| 1447 | jerk P99 | 20.78 | 10.17 |
| 1447 | rotation MSE | 0.094666 | 0.094275 |

对比视频为 `repair_gt_raw_repaired_fullspeed.mp4` 与
`repair_gt_raw_repaired_boundary_slow4x.mp4`，列顺序固定为 GT、原始 blend7、
修复 blend7。视觉确认前不执行全验证集后处理统计，也不把该安全层冻结为默认值。

在用户完成盲评前：

1. 不把 blend7 写成最终默认值，只记录为统计推荐；
2. 不启动新的 500-epoch 训练；
3. 不新增不可验证的自适应后处理结论；
4. 服务器端已无必要计算，后续工作均可在本地完成。

## 关节布局边界

当前同步模型训练、GT 输出和预测在同一 `beat_sync_v1_141_channels_v1` 布局内，
因此本记录的模型内比较有效，本次 T-pose 不要求重训。但该布局与原仓库命名的
`spine_neck_141` 关节子集不同：前者包含 Hips、更多 Spine 与 Head 通道，也有
不同的手指根选择。若论文要宣称与原作者在完全相同 141 维关节子集上公平对比，
必须另建带 layout ID 的 canonical cache 并重新训练；不能把当前结果冒充该口径。
