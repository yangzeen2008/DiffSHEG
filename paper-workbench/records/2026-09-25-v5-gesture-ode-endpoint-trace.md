# R-2026-09-25-005：粉色候选 ODE 末段抖动精确追踪

## 问题与协议

接续 [E-026 历史条件探针](2026-09-25-v5-chain4-history-probe.md)，检查残余抖动是否只是 RK4/50 积分步数不足，以及模型的临时干净动作估计何时出现高频运动。仅使用原短筛存档的四链、两种子验证数据；固定同一候选权重、前一生成窗口、音频、随机种子和真实批次，追踪下一窗口提交区 `[20,30)`。完全关闭 release、限速、平滑；无训练或权重修改。

模型约定为 `x_t=(1-t)x_0+tε`、`v=ε−x_0`，每个 RK4 步首个速度场调用的临时干净动作估计为 `x̂_0=x_t−t v_θ(x_t,t)`。在 SO(3) 上计算手臂物理帧段内 jerk。早期 `x̂_0` 仅为中间估计，不是可发布动作。三次 RK4/50 重放与保存输出**逐值一致（max abs diff=0）**，排除追踪器改写轨迹。

## 观察

| 已存档短筛样本 | GT jerk | `t=0.22` 的 `x̂_0` jerk | 最终 jerk | 末段变化 | RK4/100 最终 jerk |
|---|---:|---:|---:|---:|---:|
| chain4 / offset1 / seed1234 | 0.959 | 4.901 | 7.847 | +60.1% | 7.832 |
| chain4 / offset5 / seed5678 | 1.211 | 3.983 | 5.771 | +44.9% | 5.779 |
| chain1 / offset1 / seed5678 | 5.270 | 3.369 | 4.332 | +28.6% | 未测 |

三段临近 `t=0` 时从中段低点再次升高；但第三段 GT 本身更动态，最终 jerk 仍低于 GT，因此不能把每次上升都定义为质量恶化。两段高抖样本把 RK4 从50加到100步，最终 jerk 仅变化约 −0.19% 与 +0.13%，旋转 MSE 也基本不变；**步数不足不是这两段残余抖动的主要解释**。最终高频运动发生在模型原始样本内，而不是 BVH 导出或后处理制造。

后续 [E-028 八窗审计](2026-09-25-v5-ode-panel8-cancellation.md)澄清：上表的“末段上升”特指临时 `x̂_0`，不是实际 ODE 状态 `x_t` 的 jerk 上升。八窗中实际状态 jerk 全部下降；请勿将 E-027 解读为模型更新持续向状态注入抖动。

另以同一初始噪声和 GT 未来构造离线桥接状态。真实桥接的姿态误差低是构造所致，尤其 `t→0` 时 `x̂_0` 数学上趋近注入的 GT，**不可据此声称模型会自行生成该姿态**。中间时间点的 jerk 方向也不一致，所以这项对照**不能单独证明“偏离训练轨迹”是唯一根因**。

## 判断与后续门槛

这是3窗口的有界机制诊断，不替代五链100窗口统计或视觉盲评。当前判断是：粉色候选的部分段内高频运动存在于**自由采样终段**，提高数值积分分辨率无明显帮助；已有的单纯 jerk 权重×4 和 GT 前缀替换也未解决它。下一步应在固定音频、前缀和随机流下比较末段速度场与训练桥接上的时序梯度/修正方向，先做无参数更新审计，再预注册一个只改训练机制的短筛；须同时守住旋转保真和动作幅度。不得把临时 `x̂_0`、GT 桥接或推理平滑作为正式输出，不据此启动5/20/500轮，也不改默认模型。

证据：[精确 RK4/50 追踪](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_ode_oracle_bridge/report.json)、[第二段追踪](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_ode_oracle_bridge_o5_c4_s5678/report.json)、[第三段追踪](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_ode_oracle_bridge_o1_c1_s5678/report.json)、[第一段 RK4/100](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_ode_trace_steps100/report.json)、[第二段 RK4/100](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_ode_trace_steps100_o5_c4_s5678/report.json)、[可复现脚本](../../assets/trace_v5_gesture_only_ode.py)。
