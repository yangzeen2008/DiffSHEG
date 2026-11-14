# C-010 v536 · 原论文中的几何监督与可转用的因果证据

更新于 2026-11-12。沿用讨论 v5 和已完成 I/AT 负结果。核验 DiffSHEG 的 CVPR 正文及官方补充材料、MDM 作者的 arXiv v2。**核验范围内，没有发现只改变笛卡尔位置或有向速度监督，同时报告姿态、短窗幅度、表情与语音时序联合收益的匹配消融。** MDM 的 ICLR OpenReview PDF 返回 403，以下 MDM 数值限于已读的作者 arXiv v2，作者项目页也指向 arXiv。

| 原文 | 参数化与训练项 | 实际比较 | 对当前 FM 的证据边界 |
|---|---|---|---|
| DiffSHEG，正文 §§3.1–3.4，式 4–8，印刷页 7354–7355 | 预测扩散噪声，恢复干净动作。相邻差分 MSE 与 Huber 重建作用于轴角及表情系数的动作表示，权重按噪声、差分、Huber 为 10、1、1 | §4.5、表 1，页 7358–7359，改变表达条件流、梯度截断或网络组织。补充材料 PDF 页 14 表 3–4 检验音频特征、表达输入或口型基线 | 原相邻差分在动作表示上计算。没有隔离 FK 腕点或其有向速度损失 |
| MDM，§3，式 2–6，PDF 页 4–5 | 直接预测干净动作。位置项比较 FK 坐标，速度项比较动作表示的一阶差分。接触项约束预测足点在真值接触帧的位移 | §4.2、表 3–4，PDF 页 8，只对照有无足接触项。§4.1 的文本任务声明未加这些几何损失 | 足部接触结果适用于原动作类别任务。缺少单独位置项或速度项消融，也缺少表情与语音时序端点 |

DiffSHEG 表 1 的架构消融中，完整模型相对四个变体在两个数据集的三个 Fréchet 指标均较低。按表头口径，BEAT 的 BA 0.914 低于无 Detach 的 0.917，反向流的表情与手势多样性 0.583、0.553 高于完整模型的 0.539、0.536。SHOW 的 PCM 0.912 低于四个变体的 0.926–0.932。补充表 3 移除 HuBERT 后 FED 从 331.72 降至 325.91，而 Lip-MSE 从 0.1185 增至 0.1612，FGD 从 438.93 增至 495.86。补充表 2 对照的是模型之间的 3D 关节平滑与敏捷度，完整模型 AE 为 0.628，CaMN 为 0.617。完整模型的 Vel 与 MLVS 比 CaMN 更接近参考。用户研究和口型分数可描述原比较，归因范围仍受原变体定义约束。[CVPR 正文](https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_DiffSHEG_A_Diffusion-Based_Approach_for_Real-Time_Speech-driven_Holistic_3D_Expression_CVPR_2024_paper.pdf#page=7) · [官方补充材料](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Chen_DiffSHEG_A_Diffusion-Based_CVPR_2024_supplemental.pdf#page=12)

MDM 加回足接触项时，HumanAct12 的 FID 0.080→0.100，动作准确率 0.990 持平，多样性 6.810→6.860 更接近原模型测得的参考 6.880，多模态 2.580→2.520 远离参考 2.590。UESTC 的测试 FID 13.08→12.81 改善，训练 FID 9.69→9.98 与准确率 0.960→0.950 退化，多样性 33.10→33.02 远离 33.34。多模态 14.06→14.26 相对 14.16 在表格显示精度下等距。作者同时报告无足接触版本的可见抖动或不自然动作。这些均为原表描述，未据显示精度或区间宣称显著性。[MDM 作者原文](https://arxiv.org/pdf/2209.14916v2#page=8)

当前 FM 的时间约定为数据 t＝0、噪声 t＝1，源码从预测向量场还原干净端点 x̂₀＝xₜ−t·v̂。若以后出现可准入的方向信号，最小辨别对照应在同一已认证状态、相同条件和历史支持上，仅改变同腕笛卡尔向量的方向信息，配对一个同幅度的标量对照。两边的单位、帧掩码、初始权重、噪声、采样和更新资源须匹配。至少分别读出姿态、原生与腕部整窗/短块幅度、原始及逐向量导数、表情、协调和完整原成本。v531–v532 说明幅度或导数模长一致仍可能隐藏几何退化。v534–v535 的已发布原生有符号结果约束描述范围，仍没有给出实际腕部方向。

本轮减少了把既有论文几何项当成当前 FM 联合修复证据的不确定性。原论文支持几何监督的建模思路和足接触特定权衡。三条 REGRESSION_STOP、完整 289 项成本、自然度、语音协调及原 neural 最终 RNG/flags 的未知保留。本轮仅公开文献读取与本地核对，研究主机调用、模型调用、训练与研究数据传输均为零。

唯一下一步为 C010_IAT_CARTESIAN_DIRECTIONAL_DIAGNOSTIC_AVAILABILITY。在已发布标量与评分源码中逐字段核对，现有 I/AT 是否已有可验证的世界腕部有符号幅度和导数向量误差所需统计量。

[原表数值与比较矩阵](../../logs/c010_primary_cartesian_kinematic_supervision_evidence_JSON_20261111_v1/primary_source_ablation_matrix.csv) · [来源版本、页码与成本](../../logs/c010_primary_cartesian_kinematic_supervision_evidence_JSON_20261111_v1/primary_cartesian_kinematic_supervision_evidence.json) · [唯一下一步](../../logs/c010_primary_cartesian_kinematic_supervision_evidence_JSON_20261111_v1/next_single_unit.json)
