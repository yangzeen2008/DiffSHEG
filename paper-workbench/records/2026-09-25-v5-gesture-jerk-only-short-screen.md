# R-2026-09-25-003：仅增强手势 jerk 监督的配对短筛

## 动机与唯一改动

用户审阅[E-024 粉色候选视频](2026-09-25-v5-low-lr-gesture-isolation.md)后认为不自然的大角度急转明显改善、动作更自然且更放得开，但可见细碎抖动仍是主要问题。100窗口 SO(3) 拆分显示接缝/内部 jerk 分别约为 GT 的3.11/2.29倍，上臂显著来回反向远高于 GT。当前 trainer 已在姿态重建上使用 SO(3) 速度/加速度/jerk 的 GT 对齐监督；本次只检查**现有 jerk 项的权重是否不足**，不添加后处理、新损失或改表情。

同 E-024b 的原 E4 初始化与 755 步 Adam 状态、512 个训练目标、64 次更新、batch8、LR `2e-5`、仅 `encoder_ges` 更新、四条验证链×两个采样种子、20+10+4、RK4/50、全部后处理关闭。唯一差别是 `jerk_loss_weight:100→400`；速度、加速度、top-k tail、主 FM、x0、表情各损失和共享/表情参数不变。64 步配对条件/随机流哈希一致；首步仅手势 jerk 损失项精确变为四倍，其他分项逐值一致。训练后非手势参数/运行统计与 E4 逐值一致；验证表情输出与 E4 逐值一致。

## 结果与判定

| 四链双种子短筛 | E-024b 粉色候选 | jerk×4 单变量 | 相对 E-024b |
|---|---:|---:|---:|
| 旋转 MSE (rad²) | **0.14157049** | 0.14159142 | +0.0148% |
| 手臂段内 jerk RMS | 5.993418 | **5.945157** | −0.8052% |
| 手势速度 / GT | 1.062609 | 1.055720 | −0.6482% |
| 嘴/下颌 MSE | 0.00570493 | 0.00570493 | 逐值相同 |
| 全表情 MSE | 0.01533845 | 0.01533845 | 逐值相同 |
| 手臂窗口内幅度 RMS | 11.681° | 11.643° | −0.325% |

8 组配对中 jerk 6 组下降、2 组上升；旋转误差 4 组下降、4 组上升。预定短筛门槛要求同时不加重旋转误差和 jerk，且表情不变、速度/GT在 `[0.9,1.2]`；**旋转误差门槛失败**，仅有 0.8% 的平均 jerk 改善且运动幅度继续轻微下降。没有保存新权重，没有启动100窗口或更长训练，不提升默认模型。这不能证明 jerk 损失“无效”，只否定“同预算、现有训练路径下把这一项乘四就足够修复可见抖动”的具体候选。

证据：[训练/验证协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_jerk_x4_screen/protocol.json)、[逐步日志](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_jerk_x4_screen/training.jsonl)、[双种子配对报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_jerk_x4_screen/report.json)、[幅度与关节拆分](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_jerk_x4_screen/motion_analysis.json)、[实验脚本](../../assets/probe_v5_adam_state.py)。

## 下一步边界

接下来应优先确认为什么单步监督已有 SO(3) 时序项，却在自由 ODE+自生成历史中出现高频往返：分别考察采样时的局部速度场/重建姿态、训练目标的条件历史分布和接缝/段内错误贡献。不能把这个负结果直接归结为“需要更大 jerk 权重”，也不能用推理平滑伪装为模型学会了连续动作。任何新训练方法仍需同起点/同预算短筛，再按约定通过 smoke→五轮 pilot→同100窗口纯输出门槛。
