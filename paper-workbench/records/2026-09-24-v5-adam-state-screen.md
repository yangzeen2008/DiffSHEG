# R-2026-09-24-006：保留 Adam 状态的短程训练对照

## 问题与协议

[E-020](2026-09-24-v5-generated-history-screen.md) 的 GT 历史与生成历史两组都发生明显连续输出退化。[E-021](2026-09-24-v5-offline-repair-audit.md) 确认，同一个首步梯度下，新 Adam 的更新量为保留 E4 优化器状态的 4.21 倍，方向余弦约 0.473。这里检验**是否只因重置优化器就显著改变 64 步短训后的结果**，并继续用未更新原模型作质量参照。

复用 E-020 的 64 个训练目标、batch8 顺序、GT 历史条件、各步种子、LR 0.0002、损失和 BN 训练行为。两个适配组都从同一个 v5-A E4 权重出发；此前 E-020 GT 对照是新 Adam，本轮加载同一 checkpoint 中已运行 755 次的 Adam 状态。保留组训练 64 次后应为 819 步。除优化器状态来源外，训练协议一致。旧组保留 E-020 原始日志/输出，未在本轮重新执行；首步全部 loss 与逐步 mask、表情条件、flow 时间和随机流核对用于建立配对性。

验证沿用 E-020 的四条固定验证链、每链六窗、种子 1234/5678、RK4 50 步、全部后处理关闭。只评分后五窗新提交的 `[20,30)`，即 200 个唯一物理帧、双种子每组共 400 帧。原模型、新 Adam 短训及保留 Adam 短训在同一评分区比较。四链/双种子不是独立重复训练，不足以单独放行正式试训或推理默认值。

## 执行与结果

保留 Adam 状态的 64 次更新、双种子闭环验证已完成，耗时 174.53 秒。E4 来源 checkpoint SHA-256、训练源码、缓存与统计绑定通过；首步损失与旧组精确一致，全部 64 步条件与随机流哈希逐步一致；源优化器步数 755→819。原 checkpoint 与训练源码保持不变，没有保存适配模型权重。

| 同一四链/双种子 | 未更新原模型 | 新 Adam 64 步 | 保留 Adam 64 步 |
|---|---:|---:|---:|
| 旋转 MSE (rad²) | 0.155939 | 0.157113 | **0.171174** |
| 手臂段内 jerk RMS | 6.430741 | 14.034837 | **13.818820** |
| jerk / GT | 2.3205 | 5.0644 | **4.9864** |
| 手势速度 / GT | 1.1445 | 2.7308 | **2.7134** |
| 嘴/下颌 MSE | 0.005705 | 0.004508 | **0.005502** |
| 全表情 MSE | 0.015338 | 0.010640 | **0.011744** |

相对未更新原模型，保留 Adam 组的 jerk **+114.89%（8/8 配对全部变差）**、旋转 MSE **+9.77%**、手势速度比约 **+137.08%**。相对新 Adam 短训，它的 jerk 仅低 **1.54%**，同时旋转 MSE 高 **8.95%**、嘴部 MSE 高 **22.05%**。因此保留原状态未建立不退化参照；“新 Adam 更新首步偏大”成立，但不足以解释共同输出退化。

[离线运动拆分](../../assets/analyze_v5_adam_state.py)在相同新提交区检查关节和运动幅度。两种短训都使左右上臂、前臂、手部等多个关节的段内 jerk 大幅上升；保留组前臂 `RArm1` 为 18.08，未更新模型 7.67，GT 4.66。全身窗内相对首帧运动幅度 RMS 为原模型 7.83°、新 Adam 9.72°、保留 Adam 9.95°、GT 9.97°，**总体幅度并未爆炸**。保留组手臂速度超过 30°/帧的比例约 0.104%，本范围未出现 >60°/帧。问题主要表现为多个手臂关节的高频段内抖动，而不是个别巨大翻转。[原始关节结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_screen/motion_analysis.json)。

证据：[执行脚本](../../assets/probe_v5_adam_state.py)、[完成状态](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_screen/status.json)、[原始报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_screen/report.json)、[输出数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_screen/outputs.npz)、[逐步训练日志](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_screen/training.jsonl)。

## 增加训练目标覆盖面，同预算复核

保留同一 E4 权重和 Adam 状态、64 次更新、batch8、LR 0.0002、各步种子及验证协议。首 8 个 batch 与上一轮逐项重现，此后 56 个 batch 从训练集随机但固定地选出 **448 个未用过的目标**，合计 512 个不同窗口。完整索引记录在协议中，未使用验证集。除重复程度外，目标选样及其分布也发生变化，不能把它解释成严格的单因素“去重”效应。

| 同一四链/双种子 | 未更新原模型 | 保留 Adam、64 目标重复 | 保留 Adam、512 个不同目标 |
|---|---:|---:|---:|
| 旋转 MSE (rad²) | 0.155939 | 0.171174 | **0.164219** |
| 手臂段内 jerk RMS | 6.430741 | 13.818820 | **16.930835** |
| jerk / GT | 2.3205 | 4.9864 | **6.1093** |
| 手势速度 / GT | 1.1445 | 2.7134 | **3.4110** |
| 嘴/下颌 MSE | 0.005705 | 0.005502 | **0.008191** |
| 全表情 MSE | 0.015338 | 0.011744 | **0.013633** |

增加目标后相对重复组，旋转误差虽降 **4.06%**（6/8 配对），jerk 却增 **22.52%**（7/8 更差），速度增约 **25.71%**、嘴部 MSE 增约 **48.87%**。相对未更新原模型 jerk **+163.28%（8/8 更差）**。所以单纯增加样本覆盖面未建立稳定参照，也不能从本试验推断重复样本是唯一根因。

证据：[协议与512索引](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_diverse_screen/protocol.json)、[完成状态](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_diverse_screen/status.json)、[原始报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_diverse_screen/report.json)、[配对输出](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_diverse_screen/outputs.npz)。

## 同一首批次的损失梯度

在 E4 原权重上精确重放 E-020 的第一批训练数据、条件和随机流，不更新参数。主预测项加权损失 280.807，参数梯度 L2 1634.50；全部损失梯度 L2 1777.74，全局裁剪阈值 0.5。**梯度范数比的是加权损失对应的真实参数梯度，不是把标量损失大小当成训练作用。**

| 加权项或损失组 | 梯度范数 / 主预测项 | 相对主预测项方向余弦 |
|---|---:|---:|
| 四个手势时序项合计 | **13.03%** | 0.171 |
| 三个表情时序项合计 | **1.08%** | 0.044 |
| x0 重建项 | **6.67%** | 0.846 |
| 当前全部损失 | **108.76%** | **0.992** |
| 手势时序组再乘 2 后全部损失 | 113.19% | 0.973 |
| 手势时序组再乘 4 后全部损失 | 125.69% | 0.912 |

这说明该批次的总更新方向仍由逐帧主预测项主导；时序组并非零梯度，且提高组权重可能显著旋转更新方向。**单批次方向不能说明 64 步后动作质量会改善**，因此只允许同数据/同优化器/同预算的短程筛选，不能直接改生产损失。来源：[逐项梯度](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_screen/first_batch_gradient_report.json)、[分组与乘数反事实](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_screen/first_batch_group_gradient_report.json)、[审计脚本](../../assets/audit_v5_loss_gradients.py)。

同一首批次、固定相同的随机噪声和 dropout、只控制 FM 时间为 `t=0.1/0.5/0.9` 的额外检查显示：

| FM 时间 | 手势时序组梯度 / 主项 | 表情时序组梯度 / 主项 | 当前总梯度与主项余弦 |
|---|---:|---:|---:|
| 0.1 | **0.703%** | 0.077% | 0.99997 |
| 0.5 | 11.175% | 1.196% | 0.99397 |
| 0.9 | 13.315% | 1.083% | 0.99187 |

当前 `x0_hat = x_t − t·v_pred`，而 `x_t=(1−t)x0+t·x1`；因此临时姿态误差为 `t·(v_target−v_pred)`。在小误差近似下，其时序平方损失天然带 `t²` 抑制。固定时间实验与此方向一致。**这不是证明低 t 导致了可见抖动**；三点一批数据不足以决定时间重加权公式，接近零时直接除以 `t²` 还可能数值放大。来源：[固定时间梯度原始结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/optimizer_state_screen/first_batch_time_gradient_report.json)。

## 时序组四倍权重的有界筛选

与上面的 512 目标参照逐批匹配、从同一 E4 权重及保留 Adam 状态开始，只把四个手势时序损失的权重统一乘 4；主预测、x0、表情项保持原值。64 次更新后沿用同一四链/双种子纯输出验证。权重组放大不等同于定位单个损失项，候选必须相对**未更新原模型**也通过整体质量检查。

**完成但否决**。64 步耗时及双种子验证共 177.42 秒。512 个训练目标、全部 64 步的条件与随机流哈希与参照一致；首步主预测、x0 和表情损失逐值一致，四个手势时序损失约为对照的四倍。原 checkpoint 与训练源码哈希不变，未保存候选权重。

| 同一四链/双种子 | 未更新原模型 | 512 目标原权重 | 512 目标手势时序×4 |
|---|---:|---:|---:|
| 旋转 MSE (rad²) | **0.155939** | 0.164219 | **0.148807** |
| 手臂段内 jerk RMS | **6.430741** | 16.930835 | **16.459894** |
| jerk / GT | **2.3205** | 6.1093 | **5.9394** |
| 手势速度 / GT | **1.1445** | 3.4110 | **2.9421** |
| 嘴/下颌 MSE | **0.005705** | 0.008191 | **0.007720** |
| 全表情 MSE | **0.015338** | 0.013633 | **0.019077** |

相对同样 512 目标的原权重参照，旋转 MSE −9.38%（6/8 改善）、jerk −2.78%（5/8 改善）、速度比 −13.75%；但**全表情 MSE +39.93%（8/8 更差）**。相对未更新原模型，旋转 MSE −4.57%，但 jerk **+155.96%（8/8 全部更差）**、速度比 +157.07%、嘴部 MSE +35.31%、全表情 MSE +24.37%。不能以旋转误差的单项改善放行。

[五组输出的关节拆分](../../bvh_output/root_motion_validation/principal_v5_temporalA/temporal_weight_screen/motion_analysis.json)显示，四倍权重后的 `RArm1` jerk RMS 为 23.14，未更新原模型为 7.67、GT 为 4.66；全身窗内运动幅度约 10.13°，接近 GT 的 9.97°，仍主要是段内高频问题而非整体幅度缺失。该组所有输出仅用于离线证据，不作为推理模型。

证据：[候选脚本](../../assets/probe_v5_adam_state.py)、[协议与有效权重](../../bvh_output/root_motion_validation/principal_v5_temporalA/temporal_weight_screen/protocol.json)、[完成状态](../../bvh_output/root_motion_validation/principal_v5_temporalA/temporal_weight_screen/status.json)、[原始报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/temporal_weight_screen/report.json)、[配对输出](../../bvh_output/root_motion_validation/principal_v5_temporalA/temporal_weight_screen/outputs.npz)。

## 决策边界

保留 Adam 状态、增加样本覆盖面和四倍手势时序权重都未建立稳定参照。**停止沿“继续堆权重”方向试训，不启动五轮、20 或 500 epochs，不改变推理默认值。**后续优先检查训练单步去噪监督与整条 ODE 闭环轨迹质量的差距，尤其是近终点低 t 的时序梯度及已知前缀边界。先做无参数更新的时间权重数值/梯度审计，明确剪裁和有限值边界，再提出单一机制修订；仍需通过有界对照与原 100 窗口纯输出门槛。所有候选权重不作为可部署 checkpoint。
