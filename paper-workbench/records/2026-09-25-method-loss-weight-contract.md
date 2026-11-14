# R-2026-09-25-077：v5-A第三章损失公式与权重绑定

## 核对对象

本轮对照[五轮v5-A归档配置](../../checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json)、[正式训练损失](../../trainers/ddpm_beat_trainer.py#L343)、[手势/表情时序工具](../../utils/temporal_training.py)、[前缀掩码](../../utils/prefix_conditioning.py)及[主损失通道归约](../../utils/training_safety.py#L39)，补写[第三章3.5节](../../article/thesis_draft.md#35-训练目标的实现口径与权重)。仅改论文/工作台，不改训练代码、权重、数据或推理默认值，也不跑模型。此表**只绑定该归档配置**，不扩展为旧FM_v6、DDPM或未来长训的共同配置。

## 源码与配置一致的损失账本

| 实际启用项 | 系数 | 实现中未被该系数表达的关键口径 |
|---|---:|---|
| 联合速度场MSE | 1000 | `expr_weight=1`，每帧192通道均值；`fm_prefix_loss_free_only=true`，前缀不计入。 |
| 手势SO(3)相对旋转向量一/二/三阶MSE | 1000 / 500 / 100 | 一阶为`Log(R_tᵀR_{t+1})`轴角向量，二/三阶为这些向量的普通差分。关节权重1/手臂4/小臂6；含20已知到14自由的边界差分。 |
| 手臂链一阶误差top 10% | 250 | 在有效未来差分帧内按样本选最差10%的手臂链关节逐坐标MSE，不用上述加权平均归约。 |
| 干净状态重建 | 100 | 单次`xhat0`的归一化联合特征Smooth L1，输入乘语义`1+sem`后按`beta=0.1`计算；前缀不计。 |
| 原表情系数一/二/三阶MSE | 1000 / 500 / 100 | `fm_joint_expression_temporal=true`；以训练集表情标准差还原差分单位，自由终点掩码，不加手势关节/帧权重。 |
| 6D正交重投影 / 多样性 | 未启用 | `rot_6d=false`；`diversity_loss_weight=0`。配置里`ortho_loss_weight=.01`因6D门控不生效。 |

手势时序有效差分终点为14帧，包括10提交与4前视。对有前缀的这14个终点，各阶前三项边界/尾部合计权重8，其余11项权重2；归约除以本样本有效权重总和，故8/2只是**相对强调**，不等于把损失整体放大四倍。无前缀样本不施加这组帧权重。[E-087原核对](2026-09-25-v5-temporal-support-contract.md)与[轻量回归测试](../../tests/regression/v5_temporal_support_checks.py)已覆盖这一支持域。

训练时已知区在预测时序序列中锚到提供给模型的带扰动历史，而GT时序使用真实历史；二者并非边界处完全相同。手势角度项不是完整ODE长窗轨迹的微分损失，也不是直接以预测/GT相对旋转间测地角构造的加速度或jerk。高系数不能证明高梯度贡献，尤其低时间点的实际梯度已有[独立审计](2026-09-25-v5-independent-train-lowband-replication.md)；单次预测边界动态代理对完整ODE的关联[未过门槛](2026-09-25-v5-singlepass-boundary-proxy.md)。

## 尚未完成

第三章还缺网络结构图/模块维度细节、6D分支与轴角主体的隔离消融，以及由同协议数据支持的质量结论。论文第四章目前不应把这张损失账本写成“抖动已修复”的实验结果；[长训练准入](2026-09-25-v5-training-admission-roadmap.md)仍为NO-GO。
