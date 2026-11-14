# R-2026-09-25-072：第三章方法初稿的源码绑定与术语边界

## 核对范围

本轮只读核对当前[FlowMatching](../../models/flow_matching.py)、[联合模型前向](../../models/transformer.py#L752)、[训练损失](../../trainers/ddpm_beat_trainer.py#L350)、[前缀契约](../../utils/prefix_conditioning.py)、[滚动窗口](../../utils/window_stitching.py)及[本地v5-A配置](../../checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json)，据此补写[第三章方法初稿](../../article/thesis_draft.md)。不读验证集候选输出、不采样、不更新参数或服务器。当前源码含训练后新增的安全逻辑，**该草稿描述当前可见实现，不追认为旧FM_v6的原始方法版本**。

## 已确认的实现契约

1. v5-A状态为每帧141维关节轴角+51维表情系数、34帧窗、15 FPS；20帧显式已知前缀、10帧提交、4帧右前视。训练中20%样本无前缀，条件样本已知区加标准差`.02`的归一化特征扰动；未知未来不进入条件。[配置](../../checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json)、[构造](../../utils/prefix_conditioning.py#L75)。
2. [训练路径](../../models/flow_matching.py#L85)在**归一化联合特征空间**独立采样`z=randn_like(x0)`与`τ~U[0,1]`，令`xτ=(1−τ)x0+τz`、监督`u=z−x0`，由单次前向的`x̂0=xτ−τvθ`形成辅助时序/重建目标。这条直线不是SO(3)测地线；源码中未发现批内最优输运配对、Sinkhorn或传输计划求解。**“线性条件路径”有代码证据，“总体最优输运耦合”没有**。原类注释中的OT-CFM标签不能替代后者的实现/理论证明；本轮已仅澄清注释，无行为变更。
3. [联合网络](../../models/transformer.py#L752)先计算表情速度`v_E`；在`fm_expression_condition=x0`时构造`Ê0=Eτ−τv_E`并`detach`，已知表情区以条件值锚定；再把该估计同音频特征拼接作为手势分支条件。手势分支梯度不会经`Ê0`反传至表情速度分支；**不能据此说共享音频/其他参数完全无梯度干扰**。
4. [正式损失](../../trainers/ddpm_beat_trainer.py#L350)把速度场MSE加到总损失；手势时序在局部SO(3)上取相邻相对旋转的对数，再构造速度、加速度、jerk差分，已知前缀先锚回条件，mask只统计自由端点且包含已知/自由边界；表情时序按系数线性差分并另有联合分支权重。`x̂0`重建用Smooth L1/Huber形式。所有这些项约束的是**一次训练式直线路径的预测**，不是实际多窗RK4/50闭环轨迹的直接损失；[E-087支持域](2026-09-25-v5-temporal-support-contract.md)与[E-089代理负门槛](2026-09-25-v5-singlepass-boundary-proxy.md)必须一并说明。
5. [采样器](../../models/flow_matching.py#L164)从`τ=1`噪声积分至`0`；当前配置50个RK4步，每步4次网络评估，共200 NFE/窗。推理窗口只把前窗已提交区的20帧作为下窗已知前缀，右侧4帧前视不作为已提交输出；初窗无自生成历史。[窗契约](../../utils/window_stitching.py#L112)。release blend、角速度限制与平滑为独立的可选推理后处理；v5-A纯输出评估关闭三者，不能在方法描述中把这些后处理效果写成模型自身能力。

## 写作与实验边界

第三章可陈述公式、信息流和现有实现，不可提前宣称“最优耦合已实现”“1步RK4只有1次网络调用”“时序损失根治闭环抖动”或“无后处理已自然”。[v5-A五轮纯输出记录](2026-09-24-local-v5-pilot-validation.md)显示100窗仍有抖动/表情与幅度取舍，长训练未获放行；[训练准入](2026-09-25-v5-training-admission-roadmap.md)仍有效。论文第一章旧OT-FM、性能和自然度表述尚需与第三章及文献查新统一，本轮先对摘要的方法名称加说明，不把整章理论结论当作已验证实验。
