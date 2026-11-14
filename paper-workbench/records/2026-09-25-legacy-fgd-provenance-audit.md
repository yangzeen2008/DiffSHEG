# R-2026-09-25-071：旧FGD主对比的模型与评估器来源审计

## 只读盘点

目标是检查旧文档中 `FM_v6 36.5` 对 `DDPM_v1 379.3` 的FGD主张能否从**当前本地材料**直接复算。只读取目录清单、文件长度、`opt.txt`、旧表、[独立评估入口](../../eval_metrics.py)、[评估网络加载](../../trainers/ddpm_beat_trainer.py#L764)和[图脚本](../../article/plot_figures.py)；没有`torch.load`多GB旧checkpoint、运行推理/FGD、下载权重或访问服务器。文件**存在不等于属于旧表的正确epoch/模型**，`opt.txt`是后来测试模式记录，不能充当冻结训练配置。

| 当前本地候选 | 观察 | 可作何用 |
|---|---|---|
| `checkpoints/beat/beat_DDPM_v1/model/pck_best.tar` | 存在，约1.87 GB；目录与旧表DDPM_v1同名 | 只可列为候选；未核对内部epoch、模型/布局、旧测试日志和评估样本。 |
| `checkpoints/beat/beat_FM_v1/model/{pck_best,fgd_best}.tar` | 两份存在，约1.87 GB/份，目录名是FM_v1 | **不能改称FM_v6**。 |
| `checkpoints/beat/beat_FM_aa_velAcc/model/{pck_best,mse_best}.tar` | 两份存在，约1.87 GB/份；[六月统一消融表](../../article/experiment_results.md#十500-epochs-统一消融与表示对比实验修复版)的`23.05%`行对应`FM_aa_velAcc`、500 epoch、vel/acc=`100/50` | **不是五月FM_v6**所述1000 epoch、vel/acc=`500/200`的可互换别名。旧PCK 23.05%来自六月DDPM_v2对照，不应并入五月FGD 36.5/379.3称同一次主实验。 |
| `checkpoints/beat/beat_FM_v6/` | 不存在 | 本地无法按旧表给出的模型名定位最终`pck_best.tar (ep1009)`。 |
| `data/BEAT/beat_cache/beat_4english_15_141/weights/ges_axis_angle_300.bin` | **不存在**；这是当前[`eval_metrics.py`](../../eval_metrics.py#L52)为手势FGD指定的权重位置 | 缺少该精确评估器来源与SHA，当前入口不能无修改地重算旧FGD。 |
| `feature_extractor/ges_axis_angle_300.bin` | 存在但长度**0字节**；`gesture_autoencoder_checkpoint_best.bin`是另一名称的小文件 | 0字节占位不可加载，更不能私自改路径将另一权重当作同一FGD评估器。 |

旧[结果文档](../../article/experiment_results.md#同评估器-fgd-对比-ddpm-vs-fm)宣称同一自训练300epoch、141D评估器，报告 **per-clip FGD mean/median/min** `379.3/158.7/37.5` 与 `36.5/33.2/17.8`，并称该评估器在BEAT train约38,515样本训练。当前代码的[`FIDCalculator.frechet_distance`](../../datasets/data_tools.py#L417)对输入嵌入**整体**估均值/协方差后算一个Fréchet距离；[训练器](../../trainers/ddpm_beat_trainer.py#L1325)与[独立入口](../../eval_metrics.py#L254)都是先汇集嵌入。当前路径并不能解释旧表的逐clip mean/median/min，旧逐clip脚本/结果数组尚未定位。不能以当前总体FGD与旧表“mean=36.5”作字面比较。

旧稿另一节的`PCK 23.05% vs 20.56%`明确属于2026-06统一归一化轴角消融`FM_aa_velAcc`对`DDPM_v2`，而`FGD 36.5 vs 379.3`属于旧稿2026-05`FM_v6`对`DDPM_v1`。**目前摘要把两对不同实验身份的胜出数字写成同一“Ours vs DDPM”叙述，证据链不成立。**这不是断言任一旧数字错误，而是不能把不同对照拼成一张同条件主结果表。[指标空间审计](2026-09-25-metric-definition-and-claim-boundary.md)另已指出当前手势PCK为SO(3) 0.5rad，不能直接与六月归一化轴角PCK互用。

[图脚本](../../article/plot_figures.py#L24)把FGD采样步数数组、`379.3`DDPM参照及其他主图数据硬编码为常量；图像只是旧文档的派生品，**不是额外独立证据**。本轮没有运行图或改动旧原始表格数字。

## 当前判决与解除条件

**C-004及FGD主对比暂不得作为论文确认优越性结论。** 先找到原FM_v6 epoch1009检查点、DDPM_v1冻结权重、同一个非空FGD评估器权重及其训练记录、原逐clip脚本/索引与输出、关节/归一化配置和旧日志，再绑定SHA后复算；若找不到，保留历史探索记录，但论文主表须换为重新测得的同模型身份、同评估器和同样本结果。不得把本地FM_v1、FM_aa_velAcc或v5权重改名为FM_v6，也不许用随机初始化/0字节评估器。未设计新训练实验，不改变v5 E4或推理默认值。
