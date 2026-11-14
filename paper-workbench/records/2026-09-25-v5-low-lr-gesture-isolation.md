# R-2026-09-25-002：低学习率与手势分支隔离短筛

## 问题与先验

[E-022](2026-09-24-v5-adam-state-screen.md) 中保留 Adam 状态但沿原学习率 `2e-4` 做 64 次更新，四条验证链/双种子闭环手臂 jerk 从原模型的 6.431 升到 13.819 或 16.931；[E-023](2026-09-25-v5-time-balanced-temporal-screen.md) 的低时间点时序补偿虽较同预算对照略有作用，但仍严重退化。先单独降低 E4 续训学习率，再依据结构只更新手势分支，以避免改善手臂的同时破坏嘴部。

`UniDiffuser` 的表情速度场先由 `encoder_exp` 预测，干净表情估计 `expr_cond=(expression−t·exp_noise_t).detach()` 再作为 `encoder_ges` 的条件。`time_embed`、`encoder_aud` 仍共享。因此“只训手势”须同时固定表情分支、共享参数和这些模块的运行统计；仅把 `encoder_exp` 参数梯度置空不够，因为 train-mode BatchNorm 仍会更新 buffer。

## 对齐协议

两组均从 v5-A epoch 4 checkpoint 开始，保留原 Adam 755 步状态；固定原训练损失与全部权重、512 个不同 train 目标、64 次更新、batch8、相同输入/随机流，以及四条验证链×两个种子。验证每链六窗，只计后五窗 `[20,30)` 新提交帧，共 200 个唯一物理帧/两个种子共 400 个评分帧。`20+10+4`、RK4/50，release blend、限速和平滑均关闭。实验脚本和生产 trainer 分离；原 checkpoint 与默认推理未修改。

- E-024a：相对 E-022 的 512 目标对照仅把学习率 `2e-4→2e-5`，仍更新全模型。
- E-024b：沿用 E-024a 学习率，但完整反传与全模型梯度裁剪后只让 `encoder_ges` 执行 Adam 更新；非手势参数梯度置 `None`，非手势运行 buffer 每步恢复原 E4。非手势参数与 buffer 训练后逐值等于源模型；手势 Adam 步数 `755→819`，其他参数仍为 755。

全部 64 步条件/随机流哈希与 512 目标对照一致；首步各损失逐值一致。分支隔离组的验证表情输出与未更新 E4 模型在全部对应张量上**逐值完全相同**，不仅是平均嘴部指标相同。

## 四链双种子短筛结果

| 指标 | 未更新 E4 | 原 LR、512 目标 | E-024a 低 LR 全模型 | E-024b 低 LR 只训手势 |
|---|---:|---:|---:|---:|
| 旋转 MSE (rad²) | 0.155939 | 0.164219 | 0.143350 | **0.141570** |
| 手臂段内 jerk RMS | 6.430741 | 16.930835 | 6.019817 | **5.993418** |
| jerk / GT | 2.3205 | 6.1093 | 2.1722 | **2.1627** |
| 手势速度 / GT | 1.1445 | 3.4110 | 1.0579 | **1.0626** |
| 嘴/下颌 MSE | **0.005705** | 0.008191 | 0.008278 | **0.005705** |
| 全表情 MSE | 0.015338 | 0.013633 | 0.014487 | **0.015338** |

E-024a 相对原模型旋转 MSE −8.07%、jerk −6.39%，但嘴部 MSE **+45.11%**，不能用它替换原模型。E-024b 相对原模型旋转 MSE **−9.21%（8 组配对中的 6 组下降）**、手臂 jerk **−6.80%（6/8 下降）**、速度比 1.063，同时表情严格不变。相对 E-024a，旋转 MSE 再降 1.24%、jerk 再降 0.44%，嘴部误差回到原值。其 jerk 仍为 GT 的 2.16 倍，且 2/8 配对片段仍退化；这只是有希望的短筛，不是根治或最终质量排名。

按同一提交段计算，手臂窗口内旋转幅度 RMS 从原模型的 **12.782°** 降到 **11.681°**，而 GT 为 **14.941°**；全身窗口内幅度从 7.831° 降到 6.852°，GT 为 9.966°。手势速度比虽更靠近 GT，幅度却进一步收缩，因此不能把 jerk 下降直接解释为“动作更自然”或“时序机制根治”。[关节 jerk 与运动幅度拆分](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_screen/motion_analysis.json)提供后续 100 窗口的防塌缩参照。

预先规定的短筛门槛为：旋转 MSE 和手臂 jerk 均不高于未更新原模型，所有表情预测逐值相等，手势速度/GT 在 `[0.9,1.2]`。E-024b 四项通过，因此仅保存隔离的 `SCREEN_CANDIDATE_NOT_PRODUCTION` 权重，进入同 100 窗口纯输出复核；**不提升默认模型，不启动新一轮 5/20/500 epoch 训练**。

证据：[分支隔离协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_screen/protocol.json)、[逐步训练日志](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_screen/training.jsonl)、[短筛报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_screen/report.json)、[原始输出](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_screen/outputs.npz)、[E-024a 报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/low_lr_screen/report.json)、[可复现脚本](../../assets/probe_v5_adam_state.py)。

## 100 窗口复核

已用原 E-019 同一五段/seed1234 范围 `0:20,1000:20,2000:20,3000:20,4000:20` 完成本地**仅推理**复核：100 个手势、表情、音频窗口均齐全，耗时约 1011 秒；同一 GT 与源模型输出，1000 个共同物理帧、无后处理、原 checkpoint/生产源码哈希未变。100 个表情窗口与原模型**逐值相同**。

| 100 窗口纯输出 | 未更新 E4 | 手势隔离候选 | 变化 |
|---|---:|---:|---:|
| 全链旋转 MSE (rad²) | 0.234555 | **0.144686** | −38.31% |
| 全链速度 RMS (°/帧) | 2.79297 | 2.30837 | −17.35% |
| 全链 jerk RMS | 7.98168 | **6.39270** | −19.91% |
| 全链运动幅度 p90 均值 (°) | 32.0709 | 25.3920 | −20.83% |
| 同共同 1000 帧旋转 MSE (rad²) | 0.248381 | **0.150182** | −39.54% |
| 同共同帧 PCK@0.5 rad | 0.7760 | **0.8411** | +6.51 百分点 |
| 同共同帧 jerk / GT | 3.1490 | **2.4770** | 仍高于 GT |
| 同共同帧运动幅度 / GT | 1.5276 | **1.2264** | 更近 GT |
| 手臂最大单帧转角 | 39.78° | **44.64°** | 局部峰值更差 |

五条链的严格提交区手臂 jerk **5/5 都下降**，但旋转 MSE 仅 **3/5 下降**；chain 1 从 0.11275 恶化到 0.16907（+49.95%），chain 4 从 0.22292 到 0.24655（+10.60%）。chain 4 的手臂最大单帧转角从 36.54° 到 44.64°（+22.17%）；目前没有 >60°/帧事件。chain 3（既有 Solomon 退化样本）的手臂 jerk 从 10.416 降到 6.194（−40.54%），旋转 MSE −76.84%；但仍有 2.77×GT 的段内 jerk。chain 1 的手臂速度仅 0.813×GT，提示可能压低动作。**平均明显改善，但尚不能放行：需肉眼复查 chain 1/4 的动作缺失与局部峰值，并增加种子/范围。**

证据：[100窗口协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/protocol.json)、[完整比较](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/comparison.json)、[全链指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/pure_report.json)、[同物理帧比较](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/common_support.json)、[五链拆分](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/per_chain.json)、[100窗口推理脚本](../../assets/validate_v5_gesture_only_candidate.py)。

## 可视化审阅材料与剩余准入

三条各 14.67 秒的 GT／原 E4／隔离候选三路视频已按相同原始 BVH、相同骨架和音频、相同相机尺度制作；从左到右为 GT（橙）、原 E4（蓝）、候选（紫），仅渲染时横向平移以避免重叠。三个 MP4 已完整解码核验，**尚未获得用户对自然度与动作缺失的视觉判断**。骨架渲染不含真实脸模，不能据此评价面部观感；面部逐值一致性的证据来自原系数输出。

- [chain 1：旋转误差 +49.95%、速度仅 0.813×GT](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/visual/chain_1/comparison_fullspeed.mp4)；[4 倍慢放](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/visual/chain_1/comparison_slow4x.mp4)。
- [chain 3 / Solomon：jerk −40.54%、旋转误差 −76.84%](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/visual/chain_3/comparison_fullspeed.mp4)；[4 倍慢放](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/visual/chain_3/comparison_slow4x.mp4)。
- [chain 4：旋转误差 +10.60%、手臂峰值 +22.17%](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/visual/chain_4/comparison_fullspeed.mp4)；[4 倍慢放](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/visual/chain_4/comparison_slow4x.mp4)。

三个视频是**有标签**诊断材料，不构成盲评或视觉放行。当前 64 步候选不能当作最终模型，尤其不能从 100 窗口均值推断全验证集普遍改善。本轮本地回归 135 项通过，工作台检查无新增断链；缺失正文和参考文献是既有任务。用户观看后的观察与下一步安排见下节。

### 用户视频反馈与残余抖动定位（2026-09-25）

用户观看后反馈：**不自然的快速大角度旋转明显改善；粉色候选动作感觉更自然、放得开且更多样；主要问题仍是抖动。** 这是对上述有标签视频的主观观察，与运动幅度 p90 的单一统计量不等价；不能据后者否定用户的自然度判断，也不能把前者当成全验证集放行。

随后用[残余抖动拆分](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_full100/residual_jitter.json)对相同100窗口做只读 SO(3) 检查，严格只计每窗提交区 `[20,30)` 并分别查看长链拼接接缝/内部。候选手臂接缝 jerk RMS **9.539**、内部 **6.224**，GT 分别 **3.072/2.719**；原 E4 分别 **11.038/7.868**。因此候选两处都改善，却仍分别约为 GT 的 **3.11×/2.29×**，不能归因为纯接缝问题。

作为高频来回运动的辅助指标，统计相邻两个角速度向量均 ≥1°/帧且夹角余弦 ≤−0.3 的“显著反向”帧对：右上臂 GT **14/475**，原 E4 **289/788**，候选 **256/756**；左上臂 GT **11/418**，原 E4 **287/761**，候选 **231/734**。候选比原模型好，但相对 GT 仍频繁反向。该阈值指标不等同肉眼抖动，也可能包含刻意往返手势；然而其大幅超额、窗口内部 jerk 残余及用户视觉反馈相互一致。候选最差的提交窗为 chain 4/window 15（总索引95），手臂 jerk RMS **12.428**，GT **1.092**；chain 4/window 6、7、14、15 是优先诊断点。下一步针对真实残余高频做**单变量有界**实验，不叠加推理平滑掩盖源模型问题。
