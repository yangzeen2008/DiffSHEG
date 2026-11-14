# R-2026-09-25-079：旧6D表示消融的检查点与指标准入审计

## 范围与方法

本轮只读盘点本地6D目录、文件长度、`opt.txt`、旧[结果汇总](../../article/experiment_results.md)、[数据转换](../../datasets/beat.py#L861)、[训练/评估入口](../../runner.py#L278)、[共同旋转指标](../../utils/motion_metrics.py)与[图脚本](../../article/plot_figures.py#L285)。三个`pck_best.tar`及一份`mse_best.tar`均为PyTorch ZIP归档；仅用标准库读取各自约278 KB的`data.pkl`并**用`pickletools`解析字节码、未反序列化对象或读取1.87 GB张量存储**，只提取`ep`等键。未加载模型/GPU/FGD评估器，未采样、训练、改默认或删除任何旧文件。

## 本地证据盘点

| 候选目录/文件 | 可从本地直接确认 | 仍缺的绑定 |
|---|---|---|
| `beat_FM_6d/model/{pck_best,mse_best}.tar` | 两份均约1.87 GB，归档内部`ep=99`、`total_it=6700`；目录有`opt.txt`，但为`mode=test_custom_audio`、`batch_size=1`、`fm_sample_steps=1`、`no_fgd=true`的后续测试模式 | 旧表`FM_6d Epoch 500`对应的权重、原训练配置/缓存指纹、逐轮日志与相同评估样本。不能把本地`pck_best`改称500轮权重。 |
| `beat_FM_6D_v1/model/pck_best.tar` | 约1.87 GB，归档内部`ep=609`、`total_it=46360`；目录无`opt.txt` | 旧表v1的训练参数、epoch699结果权重/日志、FGD评估器和数据；不能仅据文件名追认。 |
| `beat_FM_6D_v2/model/pck_best.tar` | 约1.87 GB，归档内部`ep=624`、`total_it=94375`；目录`opt.txt`为后续`test_custom_audio`，记`rot_6d=true`、512/8、`ortho_loss_weight=.01`、`diversity_loss_weight=0`、`no_fgd=true` | 旧文档宣称的训练v2 `ortho=1.0`、`diversity=.01`及epoch699 FGD85.9的原训练配置/权重/日志。后续测试`opt.txt`与旧叙述不同，**不足以断定权重训练时究竟用了哪组系数**。 |

这些旧归档的pickle未见内嵌完整训练`config`/`rot_6d`键；仅有`ep`、`total_it`与标量指标等顶层字段。因此本轮既没有证明权重错误，也没有建立它们与旧消融数值的一一对应。目录名与后续测试选项只能当候选线索。

## 表示、指标和旧文档冲突

1. 当前[数据读取](../../datasets/beat.py#L861)先将缓存中的**归一化轴角**还原，再转为每关节旋转矩阵的前两列，得到原值6D手势282维；表情仍51维，联合状态333维。轴角主体为归一化141维手势+51维表情，共192维。改变表示会同时改变模型输入/输出维度和归一化空间；v5-A还多了前缀、jerk、表情时序等机制，故它与任何旧6D权重**不是单变量消融**。
2. 当前[旋转指标](../../utils/motion_metrics.py#L79)把轴角与6D均先转到局部$SO(3)$，可在**同源码、同关节、同物理帧、同样本与相同0.5 rad阈值**下比较rotation PCK/MSE；[FGD输入](../../utils/motion_metrics.py#L52)将6D转为归一化轴角。旧文档所说“唯一可跨表示对比的是FGD、两者先转Euler”不能作为当前实现说明；共同空间仍不足以替代评估器权重、样本与聚合绑定。
3. [五月6D段](../../article/experiment_results.md#七6d-旋转表示消融-fm--6d-rotation)写v1/v2 `PCK≈91%/90%`、diversity`.074/.087`、FGD`85.9`等；[六月统一段](../../article/experiment_results.md#十500-epochs-统一消融与表示对比实验修复版)又写`FM_6d epoch500` PCK`16.13%`、diversity`.6663`。这些至少属于不同评估/实验记录，不能只挑有利值合并，也不能推断6D“固有模式坍塌”或“必然改善”。
4. [旧表示对比图](../../article/plot_figures.py#L285)把`23.05/10.85/16.13`等数组硬编码，并将PCK标为“Joint Position Accuracy”；既未从当前SO(3)输出复算，也无法证明是关节位置PCK。图只作历史草图，**暂不入正文**。
5. 旧FGD的原始同一非空评估器、epoch对应权重和逐clip脚本/输出仍缺，详见[R-071](2026-09-25-legacy-fgd-provenance-audit.md)；`85.9`或`139.5`不作为已确认主表对比。

## 结论与解除条件

**E-005及旧6D v1/v2目前均不满足论文正式旋转表示消融准入**。这不是判定6D劣于轴角，也不是授权重训。若将来需要重新评估，应先冻结同一BEAT划分/关节布局/统计量、独立确认两个权重的训练配置与检查点身份，规定同一纯输出窗口/随机种/无后处理、SO(3) PCK/MSE和同一非空FGD评估器；多样性还须统一样本组与单位。若旧配置/评估器无法追回，就把这些旧数值保持历史附注，不进入主结果。新训练继续遵守[v5准入NO-GO](2026-09-25-v5-training-admission-roadmap.md)，不得为填消融表直接启动500轮。
