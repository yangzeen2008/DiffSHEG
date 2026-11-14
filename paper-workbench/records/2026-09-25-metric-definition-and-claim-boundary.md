# R-2026-09-25-069：论文指标实现口径与历史数值准入审计

## 范围

本轮只读核对[当前训练验证](../../trainers/ddpm_beat_trainer.py)、[旋转指标函数](../../utils/motion_metrics.py)、[独立评估入口](../../eval_metrics.py)、[FGD计算器](../../datasets/data_tools.py)、[v5本地配置](../../checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json)与既有结果文档。**未复算旧FM_v6/DDPM检查点、未加载FGD编码器、未跑GPU推理或新验证，也未修改模型。**以下“当前实现”不能自动追溯为2026-05旧结果的原始运行代码版本。

## 当前实现的定义

| 名称 | 实现中的量与聚合 | 正文必须写清的边界 |
|---|---|---|
| 手势 rotation PCK | 将预测/GT手势还原为局部SO(3)；每关节测地角 `e=||Log(R_predᵀR_GT)||`，`mean[ e<0.5 rad ]`，约`28.65°`阈值。[实现](../../utils/motion_metrics.py#L81) | **不是FK空间的关节位置PCK**，也不包括51维表情。与旧归一化特征空间PCK或其他阈值不可混列。 |
| 手势 rotation MSE | 同一局部测地角的 `mean(e²)`，单位`rad²`。[实现](../../utils/motion_metrics.py#L100) | 不是归一化轴角各通道MSE，也不是关节位置MSE；不能与训练时速度场MSE混称。 |
| expression-only PCK/MSE | 每个系数 `|pred−GT|<0.5` 的比例及 `mean((pred−GT)²)`。[实现](../../utils/motion_metrics.py#L108) | 仅表情模式，量纲/阈值与手势SO(3)不相同。联合模型的 `_validation_motion_metrics` 选手势分支，不会在该MSE中同时评估脸部。 |
| SRGR | 当前训练器先按帧求关节PCK，再对有语义权重的帧作 `sum(sem·PCK_frame)/sum(sem)`；全零语义时退回该批PCK。[实现](../../trainers/ddpm_beat_trainer.py#L1342) | epoch日志是**各批SRGR再按批样本量平均**，不是全验证集一次按语义权重合并；需记录语义映射、窗口/批次及fallback比例，不能直接写成跨实现的原论文SRGR复现。 |
| Diversity | 训练验证在单个batch内每50个样本成组，对不同样本的归一化手势轴角求两两平均绝对差，组均值以50计权；不足50的尾组未计。[实现](../../trainers/ddpm_beat_trainer.py#L1355) | 量纲是归一化特征L1；**不是同一音频条件多种子多样性**，受batch/排序/尾组影响。独立[`eval_metrics.py`](../../eval_metrics.py#L269)改用首个32样本组，两个入口的数值不能不加说明地混表。 |
| FGD | 评估网络 `HalfEmbeddingNet` 接收34帧**手势归一化轴角**，提取嵌入后在收集到的输出/GT嵌入总体上算高斯Fréchet距离。[编码器配置](../../runner.py#L179)、[训练器](../../trainers/ddpm_beat_trainer.py#L1325)、[公式](../../datasets/data_tools.py#L417) | 当前函数不是逐clip算FGD再取mean/median/min。评估网络权重/训练数据/特征预处理与样本集合必须同一且可追溯；其绝对值不能直接与原论文不同评估器比较。 |
| FPS | 长音频推理输出打印`已提交帧数/(预处理时间+生成时间)`为端到端FPS，另有`已提交帧数/生成时间`为采样FPS；预处理计音频特征，生成逐窗GPU同步计时。[实现](../../trainers/ddpm_beat_trainer.py#L2166) | 不等同显示器60FPS或严格实时端到端时延；对比需同硬件、batch、音频/帧数、warm-up、重复、预处理包含范围、solver和NFE。 |

训练器的有前缀验证只评分20帧已知区之后的`stride=10`个自由提交帧，条件仍为**真实历史**；可选64个无前缀首窗另报。真正滚动长序列则使用前窗自生成历史。这是不同条件分布/窗口集合；[v5记录](2026-09-24-local-v5-pilot-validation.md)的训练内`PCK=.969357`与100窗纯输出`PCK=.7760`不能被解释为同一测试集上的单一百分比差，更不能用训练内验证代替自然度。[训练器切片](../../trainers/ddpm_beat_trainer.py#L1237)。

## 旧结果的当前证据等级

- 2026-05[旧结果汇总](../../article/experiment_results.md)的`PCK 23.05%/20.56%`、`FGD 36.5/379.3`、`533 FPS`、`33.3×/1100×`是**历史记录，非本轮复算**；其指标代码版本、checkpoint、关节顺序/物理表示、样本和计时条件未在本轮完整绑定。不能把当前SO(3) PCK实现直接移植到旧表，或把v5训练内PCK与旧23%横向比较。
- 本地v5配置`no_fgd=true`且`fm_prefix_condition=true`；训练器明确规定该有前缀未来验证不得同时执行FGD。[v5配置](../../checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json)、[门槛](../../trainers/ddpm_beat_trainer.py#L1268)。所以v5五轮日志中的FGD**不是缺失的零值，而是未计算**；不能补写旧FM_v6的FGD充当v5成绩。
- 旧结果汇总写“per-clip FGD mean/median/min”，而当前训练器的FGD实现先合并嵌入再计算**一个总体距离**。尚未定位旧表的原始逐clip脚本/权重/输出，二者不能默认同口径。旧表内部对6D多样性还存在不同实验阶段/统计口径的冲突叙述，未追溯前不选有利数字写结论。
- 仓库已有面部系数误差/速度与渲染检查，但未找到可复现原论文FMD/FED或音素感知唇音同步的同评估器流水线；系数MSE、jawOpen速度或视频观感不能充当这些指标。

## 放入正文前的最小证据包

每行结果需绑定：模型与checkpoint SHA、源码/评估脚本版本、缓存与关节布局、评估器权重SHA和训练集来源（FGD）、验证文件/窗口/提交帧索引、随机种、是否GT前缀/滚动自生成、solver/NFE/后处理、指标空间及阈值/聚合方法、GPU/批量/暖机/重复与原始计时（FPS）。先以相同评估器和共同物理帧重算需要比较的模型，再更新[主张台账](../claims.md)；未绑定前正文和摘要仅能称“历史预实验提示”，不得断言显著、全面优于、自然度根治或实时部署达标。

这是**指标口径审计而非新模型质量实验**，没有产生可入正文的新数值。下一步优先寻找旧FM_v6/DDPM原始日志、评估器权重和旧脚本；若缺失，则删去无法核验的定量优越性主张或重建同口径基线，不把不同实验代拼。
