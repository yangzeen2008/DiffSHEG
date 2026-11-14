# R-2026-09-25-074：绪论第一轮原始文献核对

## 范围

只对[论文草稿1.2节](../../article/thesis_draft.md#12-国内外研究现状)中可由原论文/官方项目页核实的VOCA、FaceFormer、MeshTalk、BEAT、DiffSHEG、Flow Matching与随机插值做第一轮查证，并在[参考文献库](../references.bib)建立7个条目。没有检查现有旧实验权重、跑模型、训练或改变推理行为。网页内容为外部资料，方法与实验结论只在其各自论文协议内成立。

| 文献原始来源 | 本轮可支持的表述 | 不可从该来源外推 |
|---|---|---|
| [VOCA作者项目页](https://voca.is.tue.mpg.de/) | 成对语音/4D脸扫描，学习身份与面部运动因素，跨身份语音驱动面网格 | 所有语言/身份均达到统一商用质量 |
| [FaceFormer CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Fan_FaceFormer_Speech-Driven_3D_Facial_Animation_With_Transformers_CVPR_2022_paper.html) | 长时语音上下文、Transformer自回归3D脸网格；论文关注长序列 | 草稿原来的“解决多语种泛化与口型闭合” |
| [MeshTalk ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Richard_MeshTalk_3D_Face_Animation_From_Speech_Using_Cross-Modality_Disentanglement_ICCV_2021_paper.html) | 区分音频相关/无关运动的类别潜空间，可生成嘴部与上半脸运动 | 把它写成普通自编码器或保证所有表情自然 |
| [BEAT ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/296_ECCV_2022_paper.php) | 完整数据集原论文报告76小时、30人、四语言及情绪/语义标注，CaMN/SRGR | 把完整规模、52D原数据直接写成当前英语子集/51D预处理规模 |
| [DiffSHEG CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_DiffSHEG_A_Diffusion-Based_Approach_for_Real-Time_Speech-driven_Holistic_3D_Expression_CVPR_2024_paper.html) | 作者提出表情→手势单向信息流和outpainting，报告其协议内的主客观结果 | 把作者的“real-time”题名或结果直接当作本文改动后的实测延迟 |
| [Flow Matching, ICLR 2023](https://arxiv.org/abs/2210.02747) | 固定条件路径上的向量场回归；原论文包括OT位移路径讨论 | 把所有线性配对自动等同于已求总体最优耦合 |
| [Stochastic Interpolants, ICLR 2023](https://arxiv.org/abs/2209.15571) | 两端分布的插值及速度场二次训练目标；可进一步研究优化运输路径 | 宣称本项目已做插值路径优化或少步质量由理论保证 |

## 对草稿的处理

1. 1.2.1改为具体的三篇论文方法对照，删除无来源的“商用标准”“多语种已解决”等判断。
2. 1.2.2仅保留BEAT完整数据集的原论文事实，并明确项目子集/表情维度不能混称；没有引用来源的DiffGesture/DiffuseStyleGesture细节暂移出正文。
3. 1.2.3改为DiffSHEG原论文可支持的单向信息流与outpainting；未核实的Habibie/Yi结构和人类“天然神经同步律”暂移出正文。
4. 1.2.4删除“扩散必然高度弯曲、强迫大量小步”的泛化，区分FM/随机插值理论、条件直线路径与全局OT配对。`[@...]`引用键已加入`references.bib`，最终格式待学校模板确定。

## 剩余核对

1. 1.2.2的一对多任务动机仅按DiffSHEG作者原文保留；确定性RNN/TCN必然“平均姿态”、VAE/Normalizing Flow必然“模式坍塌/关节拉伸”等未绑定原论文的断言已暂移出正文。若要补手势生成方法史，下一轮按各原论文重建，不能据此写本方法优越性。
2. 第一章其他背景表述、论文创新性以及与GlobalDiff/GestureLSM/SemConFlow/Match-TTSG的近邻关系，尚待系统查新。七篇不是完整参考文献库，更不是“首创”证明。
3. 当前文内引用采用临时Pandoc键，尚未按学校标准生成最终参考文献章节；工作台`check`只校验章节/链接等，不等同于BibTeX编译和引文内容审稿。
