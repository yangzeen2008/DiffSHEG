# R-2026-09-25-075：单向联合FM近邻原文复核

## 范围与纠错

从[旧候选创新记录](2026-08-30-directed-joint-fm-novelty.md)的近邻列表出发，核对可公开获取的论文摘要、方法段和会议/作者页面；与当前[第三章源码契约](2026-09-25-method-chapter-source-contract.md)比较。未做系统数据库穷尽检索、复现近邻模型或运行本模型消融。论文引用是作者自己的方法与结果，**不能直接把异数据集指标相减**。

本轮查GlobalDiff时出现过一个需保留的纠错过程：只看其“Global Rotation Diffusion”题名与摘要，会误判它不是FM近邻；[原文方法3.2](https://arxiv.org/html/2511.10076v3)实际明确写conditional flow matching、线性路径及干净身体动作$x_1$回归，并先从音频预测表情再把表情并入身体条件。标题/摘要不足以否定旧台账“结构上最接近”的判断；但应精确限定它的**表情在身体流状态之外**、身体为全局6D旋转，不能说它与我们的联合状态/停止梯度速度场完全一样，也不宜把“预测$x_1$而非速度”独自当作强创新证据（给定线性路径二者可换算）。

## 同任务邻域的实现边界

| 原始来源 | 已核方法 / 任务范围 | 对C-010的影响 |
|---|---|
| [DiffSHEG CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_DiffSHEG_A_Diffusion-Based_Approach_for_Real-Time_Speech-driven_Holistic_3D_Expression_CVPR_2024_paper.html) | 扩散式联合表情/手势，表情→手势单向信息流 | 定向结构来自基线，不能声称首次表情条件手势。 |
| [Match-TTSG ICASSP 2024](https://arxiv.org/abs/2310.05181) | 文本→语音声学特征+3D骨架手势，OT-CFM联合生成；未以面部表情为输出 | 不能声称首次FM手势或首次多模态联合FM；具体体系结构只按已读摘要/作者资料核对。 |
| [GestureLSM ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Liu_GestureLSM_Latent_Shortcut_based_Co-Speech_Gesture_Generation_with_Spatial-Temporal_Modeling_ICCV_2025_paper.html) | 包含面部的多区域动作表示；RVQ区域量化、空间/时间注意力、潜空间FM+shortcut | 不能声称首次FM生成含面部的整体动作；已读方法段未见“表情先行干净估计→手势”同构路径。 |
| [GlobalDiff AAAI 2026方法正文](https://arxiv.org/html/2511.10076v3) | 音频先预测表情，再以表情和音频条件生成全局6D身体旋转；论文名Diffusion，方法实际称CFM并回归干净$x_1$ | 最直接限制“首次让CFM身体动作以表情为条件”；其表情不在身体CFM联合状态内。 |
| [HolisticSemGes/SemConFlow arXiv:2603.26553](https://arxiv.org/abs/2603.26553) | 同一论文预印本不同命名：面部/手/上身/下身复合潜空间、语音文本语义对齐及不匹配条件的对比FM | 已有包含面部的整体潜空间FM；已读方法段未见表情先行的三角速度场。不是两篇独立竞争论文。 |
| [EMODY Flow arXiv:2609.16011](https://arxiv.org/abs/2609.16011) | 音频条件下身体SMPL-X和面部FLAME的两个并行DiT流匹配生成器，情绪辅助分类 | 进一步排除“首次用FM同时做身体和表情”的宽泛主张；已读摘要，完整方法待精读。 |

## 当前写作判决

C-010仍为**候选结构差异，非已证创新**。可用于方法描述：同一$(E,G)$流状态里先估计表情速度，用停止梯度的干净表情估计条件化手势速度。不能在摘要/创新点写“首次联合FM”“首次表情条件FM”或“比上述方法更自然/更快”。即使后续检索没有找到完全相同结构，是否有独立价值仍取决于方向、$E_t/v_E/\hat E_0$条件、detach与无条件对照的同配置消融，以及表情、手势、闭环平滑度和感知指标。GlobalDiff需作直接方法对照，但其布局/数据集与v5-A不同，指标不可直接合表。

## 剩余任务

1. 完整查新仍须扩展关键词与数据库，读Match-TTSG、EMODY Flow全文和近邻引用链；此处不是穷尽搜索或优先权证明。
2. 仅将近邻**方法差异**入1.2节和参考文献库；不移植它们的FGD/延迟数值为本论文对照。
3. 训练路线仍按[NO-GO准入](2026-09-25-v5-training-admission-roadmap.md)：未获得合格连续性目标/预算与双模态门槛前，不为验证C-010直接启动新训练，更不启动500轮。
