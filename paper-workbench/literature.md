# 文献阅读与引用台账

> 先记录“这篇文献支持论文中的哪句话”，再补 BibTeX。未读原文的内容不要标记为已核验。

| Key/暂名 | 主题 | 用于章节 | 要支持的具体论断 | 原文已读 | BibTeX | 状态 |
|---|---|---|---|:---:|:---:|---|
| PCGrad / Gradient Surgery | 多任务梯度冲突 | 候选查新 | 梯度投影已有研究，限制C-063宽泛首创 | 部分 | 否 | NeurIPS原文方法片段已核，完整对照待做；[来源](https://papers.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf) |
| CAGrad | 多任务局部改善 | 候选查新 | 自动梯度组合与最差局部改善已有研究，须比较方向采集差异 | 部分 | 否 | 摘要已核，全文待精读；[来源](https://arxiv.org/abs/2110.14048) |
| DisCo | 内容与节奏解耦 | 候选查新 | 手势解耦本身不是首创，限制C-064 | 部分 | 否 | 作者项目页已读，全文待精读；[来源](https://pantomatrix.github.io/DisCo/) |
| Moving Fast and Slow | 动作表示与评价 | 候选查新 | 动作速度分布/后处理影响评价已有研究，限制C-065 | 部分 | 否 | 摘要/原文结论片段已核，完整评估待核；[来源](https://arxiv.org/abs/2007.09170) |
| HardFlow | FM硬约束采样 | 候选查新 | 用轨迹优化约束FM采样，排除泛称首次约束FM | 部分 | 否 | 摘要/公开方法信息已读，完整比较待做；[来源](https://arxiv.org/abs/2511.08425) |
| ConFlow | FM训练时约束 | 候选查新 | 约束引导训练已有方法，不把给FM加约束单独当创新 | 部分 | 否 | 摘要已核，全文待精读；[来源](https://arxiv.org/abs/2607.14424) |
| chen2024diffsheg | DiffSHEG | 1.2、2、4 | 联合表情与手势生成、扩散基线结构与速度限制 | 是 | 是 | 已登记 |
| ho2020ddpm | DDPM | 2 | 高斯前向扩散与迭代反向生成；不把参数化强加给本地基线 | 部分 | 是 | NeurIPS官方页与论文来源已核，具体基线仍需配置绑定 |
| lipman2023flow | Flow Matching | 1.2、2、3 | 条件概率路径与向量场回归 | 部分 | 是 | 摘要与来源已核，理论方法全文待精读 |
| OT-CFM | Optimal Transport CFM | 2、3 | 条件最优传输路径及采样性质 | 否 | 否 | 待精读 |
| liu2022beat | 数据集 | 1.2、4 | 完整数据规模、模态；本实验子集另核 | 部分 | 是 | 论文摘要已核，数据划分/预处理待精读 |
| zhou2019rotation | 旋转表示 | 2、3、4 | 6D连续性、Gram-Schmidt映射及其不能替代本项目质量验证的边界 | 部分 | 是 | 作者原文摘要与项目转换代码已核；全文证明待精读 |
| DiffGesture | 语音手势生成 | 1.2 | 扩散式手势生成相关工作 | 否 | 否 | 待精读 |
| DiffuseStyleGesture | 风格化手势 | 1.2 | 风格控制与扩散生成相关工作 | 否 | 否 | 待精读 |
| cudeiro2019voca / fan2022faceformer / richard2021meshtalk | VOCA / FaceFormer / MeshTalk | 1.2 | 身份/长时上下文/音频相关与无关面部运动 | 部分 | 是 | 原论文摘要与官方页已核；其他具体指标待精读 |
| mehta2024matchttsg | Match-TTSG | 1.2、2 | 文本联合生成语音声学与3D手势的OT-CFM，不生成面部 | 部分 | 是 | 摘要/机构记录核对；全文待精读 |
| liu2025gesturelsm | GestureLSM | 1.2、3、4 | 含面部多区域潜空间FM/shortcut | 部分 | 是 | 官方ICCV页与方法段核对；精确可比实验待设计 |
| zhang2026globaldiff | GlobalDiff | 1.2、3、4 | 题名Diffusion但方法正文是表情外置条件身体CFM/x1回归 | 部分 | 是 | 原文3.2核对；与联合状态的结构差异见R-075 |
| liu2026semconflow | HolisticSemGes / SemConFlow（同一预印本） | 1.2、3、4 | 复合面部/身体潜变量上的语义对比FM | 部分 | 是 | 原文方法段核对；不是两篇独立工作 |
| agarwal2026emody | EMODY Flow | 1.2、3 | 以共享语音和情绪条件驱动并行身体与面部 DiT 流匹配 | 部分 | 是 | 第 3.1–3.2 节已读。 [原文](https://arxiv.org/html/2609.16011v1) |
| wang2026talkflow | TalkFlow | 1.2、3 | 三个连续潜流联合输运，上身与表情互取当前潜状态，并监督 ODE 积分后解码的运动 | 部分 | 是 | 第 3.3–3.5 节及公式 12、14 已核。 [原文](https://arxiv.org/html/2610.40972v1) |
| saleem2026livegesture | LiveGesture | 1.2、4 | 因果音频与分区域自回归动作词元，按零前视定义流式问题 | 部分 | 是 | 原文方法与官方补充 B.3 已核。 [原文](https://arxiv.org/html/2604.10927v1) · [补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Saleem_LiveGesture_Streamable_Co-Speech_CVPR_2026_supplemental.pdf) |

## 文献进入正文前的门槛

- 已打开并阅读论文原文，而不是只依赖二手摘要。
- 作者、标题、会议/期刊、年份、页码、DOI/arXiv 信息已核对。
- 台账中写明它支持的具体句子或公式。
- 引文没有把相关性写成因果，也没有把作者推测写成事实。
