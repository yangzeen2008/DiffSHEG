# R-2026-09-25-004：粉色候选 chain 4 前缀历史配对探针

## 目的与口径

接续[E-024 残余抖动定位](2026-09-25-v5-low-lr-gesture-isolation.md)和[E-025 jerk 加权负结果](2026-09-25-v5-gesture-jerk-only-short-screen.md)。需要区分：粉色候选的残余高频运动主要来自自生成历史误差累积，还是即使给正确前缀也存在的内部生成抖动。

在原100窗口中的 chain 4 所对应源音频上，单独取 `4000:20` 的20个连续窗口，保持同一粉色候选权重、同一 seed1234、20+10+4、RK4/50、无后处理，跑两组：自身滚动预测前缀、真实动作和表情前缀。两组首窗手势/表情逐值相同；20个音频窗口与原 GT 的对应音频逐值相同。只计后19窗提交区 `[20,30)`，严格窗口内部 SO(3) 指标。

**随机流边界**：单独抽取20窗会从 seed1234 重新开始，并不等于原100窗口中第80–99窗的随机采样路径；第一窗与原100窗对应第一窗存在大差异。因此本对照只支持“同音频、同新随机起点的两种前缀条件”比较，**不是用户刚看视频的逐帧介入回放**。真实前缀同时更换手势和表情历史，不能归因到单个模态，也不能部署。

## 结果

| 后19窗提交区 | 自身前缀 | GT手势+表情前缀 | GT动作 |
|---|---:|---:|---:|
| 旋转 MSE (rad²) | 0.150986 | **0.050478** | 0 |
| 手臂速度 RMS (°/帧) | 2.362 | 2.847 | 2.956 |
| 手臂段内 jerk RMS | **6.027** | 6.668 | 3.356 |
| jerk / GT | 1.796 | 1.987 | 1.000 |

GT 前缀使旋转 MSE 下降约 **66.6%**、速度幅度更接近 GT，但 jerk **+10.6%**，仍约为 GT 的2倍。此小样本说明该条件替换可以修复不少姿态误差，**却没有解决残余抖动**；不能声称“全部抖动只由前缀累积导致”。与原模型其他片段的历史介入负结果方向一致，但仍不能据此断言唯一根因。下一步应检查自由采样中手势速度场/重建轨迹的高频反向，以及训练监督与连续采样分布差距；不再简单调大现有 jerk 权重或加推理平滑。

证据：[配对协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_chain4_history_probe/protocol.json)、[统计报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_chain4_history_probe/report.json)、[自身前缀日志](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_chain4_history_probe/sequential.log)、[真实前缀日志](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_lr_chain4_history_probe/teacher_forced.log)、[可复现脚本](../../assets/probe_v5_gesture_only_history_chain.py)。
