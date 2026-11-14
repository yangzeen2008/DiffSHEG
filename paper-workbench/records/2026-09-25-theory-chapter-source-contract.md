# R-2026-09-25-076：第二章理论基础与实现边界

## 本轮范围

补写[论文第二章](../../article/thesis_draft.md#第二章-理论基础与相关技术)的2.1–2.5节，并在[文献库](../references.bib)与[阅读台账](../literature.md)登记DDPM和6D旋转原论文。本轮只读对照当前扩散参数化、6D转换、v5-A线性条件路径与SO(3)指标定义；没有训练、推理、采样或修改模型、检查点、默认推理配置。

## 原始来源与可支持的陈述

| 来源 | 已核范围 | 本章可据此陈述 | 不应推出 |
|---|---|---|---|
| [Ho等，DDPM，NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html) | 官方论文页及论文来源；前向高斯/反向去噪基本式 | 标准离散前向噪声过程与迭代反向采样 | 本地DiffSHEG某个检查点必定只预测噪声、固定时延 |
| [Chen等，DiffSHEG，CVPR 2024](https://arxiv.org/abs/2401.04747) | 作者原文摘要及前轮来源审计 | 表情到手势的单向信息流、outpainting长序列 | 原作者感知/实时结果自动适用于本地v5-A |
| [Lipman等，Flow Matching，ICLR 2023](https://arxiv.org/abs/2210.02747) | 作者原文摘要与前轮方法核对 | 固定条件路径上的向量场回归、可用ODE采样，OT位移插值是特定构造 | 本地独立端点直线自动是总体最优传输 |
| [Zhou等，旋转表示，CVPR 2019](https://arxiv.org/abs/1812.07035) | 作者原文摘要、元数据及本地转换实现 | 5D/6D连续表示与6D Gram–Schmidt恢复的背景 | 6D变体必然解决本任务抖动或优于轴角主模型 |

原文全文的技术细节、OT-CFM专门构造和本校最终引用格式仍待进一步精读/确认；“部分已读”状态保留在文献台账，不把摘要核对写成全文已审。

## 当前源码事实与边界

1. [扩散模块](../../models/gaussian_diffusion.py#L281)有`START_X`与`EPSILON`等预测参数化；第二章只给通用DDPM前向式，实际比较需绑定基线配置和检查点。
2. [v5-A流路径](../../models/flow_matching.py#L85)在归一化动作特征中独立采样噪声、逐样本线性插值并回归`z-x0`，采样从噪声端逆积分；当前无显式运输计划。直线不等于SO(3)测地线，也不证明总体OT耦合。
3. [6D转换](../../datasets/rotation_converter.py#L398)取矩阵前两列，经Gram–Schmidt恢复矩阵；[当前v5-A配置](../../checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json)仍为141维轴角手势，6D为另一分支，不合并结果。
4. [当前旋转指标](../../utils/motion_metrics.py#L81)是局部SO(3)测地角PCK`<0.5 rad`与角平方MSE`rad²`，不是关节位置PCK、归一化特征MSE或面部系数误差。详细口径见[R-069](2026-09-25-metric-definition-and-claim-boundary.md)。
5. 2.2–2.4阐释理论和实现，不构成v5-A训练有效、自然度/实时性改善、6D消融通过或长训练放行的证据。当前训练准入仍为[NO-GO](2026-09-25-v5-training-admission-roadmap.md)。

## 后续

第三章仍需网络结构图、各损失精确权重与真实6D消融；第四章需要先绑定模型/评估器/样本/后处理/计时协议，才可写同口径主结果。本章的校模板排版、引用格式与OT-CFM专门原文仍待核对。
