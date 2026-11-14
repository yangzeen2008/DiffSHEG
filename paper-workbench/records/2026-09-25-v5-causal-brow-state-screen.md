# R-2026-09-25-112：新片段上推理可见眉毛慢状态的固定筛查

关联 **E-114**，承接[E-112可观测性](2026-09-25-v5-brow-state-observability.md)与[E-113误差时间尺度](2026-09-25-v5-brow-bias-timescale.md)。结果明确：**固定的“生成历史眉毛均值 + 当前音频”线性状态预测器未过准入门槛，不接入主模型。**它在新检查片上优于直接沿用生成历史，却明显弱于仅用拟合集估计的说话人常量，且未保留逐段均值变化幅度。此结果否决本次小型候选，不证明所有慢状态结构无解。

## 先冻结片段和门槛

从已绑定的train缓存416个源片段中，仅按元数据和`SHA256(E114-causal-brow-state-v1|clip)`排序；排除[E-102](2026-09-25-v5-audio-brow-baseline.md)用过的56片与E-100四片。四位说话人各选首1片作检查、后2片作拟合：共8拟合片、4检查片；每片固定内部连续16窗，首窗没有生成历史，只评价后15窗。所选片段、模型SHA-256、原始缓存、固定岭回归正则`0.01`、两种特征及四个准入条件，在读取标签或生成结果前写入[协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1/protocol.json)。

四条新检查片分别是`1_wayne_0_115_115`、`2_scott_0_64_64`、`3_solomon_0_78_78`、`4_lawrence_0_5_5`。这是**小型回归器**的clip隔离；原FM检查点曾用train缓存训练，不能称为对原FM的独立泛化测试。各片内窗口高度重叠，60个检查窗不能当60个独立片段。未读取sealed confirmation/holdout输出。

原低LR E14主模型在本地GPU上按固定种子完成12片×16窗闭环生成，每次已知20帧都严格取上一窗生成结果的10–29帧。共16个批次、192个窗口输出，RK4/50、没有平滑或其他后处理；采样248.5秒，峰值CUDA分配655.8 MiB，前缀/GT重叠、模型前后权重哈希均通过。**主模型零更新。**其后仅在CPU上分别拟合一次历史五维和“历史五维+当窗128维mel均值”的岭回归；归一化、说话人截距只由8拟合片计算。GT只作标签和离线评分，绝不进入检查片的状态输入。

## 预先固定的比较

目标为新提交10帧的五维物理眉毛均值。基线包括拟合集说话人常量、原样生成历史20帧均值；另外报告历史单独岭回归。固定候选为历史+mel，预测按协议截到[0,1]。检查集4片各15窗、总60个重叠窗：

| 预测 | 拟合片RMSE | 检查片RMSE | 检查片MSE | 检查片均值变化幅度/GT |
|---|---:|---:|---:|---:|
| 说话人常量 | 0.1606 | **0.1632** | **0.02664** | 约0 |
| 原样生成历史 | 0.1939 | 0.2565 | 0.06581 | 1.067 |
| 历史单独岭回归 | 0.1261 | 0.2426 | 0.05884 | 0.741 |
| 历史+mel岭回归 | **0.1178** | 0.2216 | 0.04911 | 0.663 |

固定候选相对原样历史MSE下降**25.4%**，但相对说话人常量MSE**增加84.3%**。四条检查片中仅**1/4**同时优于两个基线；四片的均值变化幅度/GT依次为**0.575、0.649、1.348、0.359**，没有一片落入预定的0.8–1.2范围。预定的“合并MSE至少优于两个基线10%、至少3/4片同时改善、所有片幅度过门槛”中，仅“优于原样历史10%”成立，候选判定**失败**。拟合片上RMSE 0.1178 到检查片0.2216的落差也表明不能用拟合收益选它。

历史原样值截到[0,1]后的检查RMSE仍为0.2565，和未截0.2565几乎相同；固定候选未截时检查RMSE 0.2219，四片幅度仍约0.575、0.650、1.351、0.466。因此失败不能简单归因于[0,1]截断。原始物理标签和说话人常量有`10^-9`量级的轻微负数，按严格零阈值会被误计越界；允许`10^-6`数值容差时两者均0%越界。原样生成历史仍有**8%**预测值越出该容差范围。范围复核与主评分分开保存，没有重算或更改预定门槛。

## 解释与后续边界

这一次把[E-102](2026-09-25-v5-audio-brow-baseline.md)的“音频单独预测”扩展为可推理取得的生成历史加音频，且换用未被前面小回归器检查过的train片。结果说明**这组固定特征、线性映射和小样本拟合不足以形成可靠慢状态**；不应在同四条检查片上调正则、加层或挑选不同片段直到通过。说话人常量在位置指标上更好，却几乎没有动态幅度，也不是动画修复方案。标量预测器没有生成完整曲线；本轮不能声称接缝/段内jerk、嘴形、手势或自然度改善。E-111的GT均值干预曾使接缝jerk恶化，进一步禁止只以均值RMSE放行。

若重新立项，应先给出不同的**可推理状态信息来源或训练分布机制**，使用新开发片和冻结门槛；首窗无历史的初始化也必须覆盖。仍不得读取预留确认输出或凭本轮结果启动正式长训练。当前主模型、采样默认、论文主结论均不提升为“抖动已修复”。

数值核验：另一份脚本以原始输出重算物理系数、clip隔离与前缀，使用**primal**正规方程独立复算分析脚本的**dual**岭回归权重、逐值预测、全部合并MSE和准入门槛；通过。记录了未截断敏感性与数值容差复核；协议/输入/源码/输出SHA-256均保存。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1/protocol.json) / [采样回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1/run.json) / [逐片与汇总结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1/summary.json)
- [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1/verification.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1/completion.json) / [范围复核](../../bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1/numeric_range_review.json) / [未截断复核](../../bvh_output/root_motion_validation/principal_v5_temporalA/causal_brow_state_screen_v1/unclipped_sensitivity.json)
- [有界采样源码](../../assets/screen_v5_causal_brow_state.py) / [分析源码](../../assets/analyze_v5_causal_brow_state.py) / [独立核验源码](../../assets/verify_v5_causal_brow_state.py)
