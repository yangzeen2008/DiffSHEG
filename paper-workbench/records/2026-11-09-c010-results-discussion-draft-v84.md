# C-010 结果与讨论 v84：clean监督与一致性不等于冻结信号锚

2026-11-09，完成[v83](2026-11-09-c010-results-discussion-draft-v83.md)指定的两原始方法筛查。**AugMix与Mean Teacher提供原生正证据，也有退化/依赖范围；二者都没有给当前G接收器一条“保留主监督就保证不丢E信号/幅度”的定理或实测证据。** 直接移植不准入实现/训练，只保留需先证明target-preserving nuisance范围的连续场一致性研究假说。未续v83准备，0模型/研究数组/AD/模拟/LAN/训练/新预算。

## 版本与证据身份

使用[AugMix作者arXiv v2](https://arxiv.org/pdf/1912.02781v2)，15页，文件SHA183541155e3778babffb84f4dd9b7bebb64cc2077174fb6a4a219b3bb73f97c4；[Mean Teacher作者arXiv v6](https://arxiv.org/pdf/1703.01780v6)，16页，SHAb2557b947c0f2b8fc85b604e2743164619771f3e36616b038048d6d46fc16025。后者是2018修订超参数版，不冒称失败的NeurIPS站点PDF字节；AugMix OpenReview页面受浏览器验证限制，也不冒称取到其站点文件。

官方源码固定到AugMix `9b9824c7c19bf7e72df2d085d97b99b3bfb00ba4`、Mean Teacher `546348ff863c998c26be4339021425df973b4a36`，14份文件逐字节SHA及Git blob SHA核对。只读源码，不执行/导入其训练、增强、TF或Torch代码，不下载模型/数据集。[完整来源索引](../../logs/c010_clean_anchor_consistency_primary_JSON_20261109_v1/source_index.json)。八个完整本地PDF页面已视觉核对公式、表格、注释与样本/运行数，文本抽取仅辅助。[视觉核验](../../logs/c010_clean_anchor_consistency_primary_JSON_20261109_v1/visual_verification.json)。

## AugMix：保留原生收益，也保留clean回退与监督路由差异

原表2 ImageNet-C clean error/mCE为standard23.9/80.6、AugMix22.4/68.4；表4 WRN CIFAR10-C为26.9→11.2。表6 AllConvNet的clean error却为6.1→6.5；p8叠加Mixup后CIFAR10-C为13.3，差于11.2。均为原生百分比，个别点不补显著性结论。表2组合方法数值64.9与正文64.1冲突另存，不用于迁移结论。[原论文](https://arxiv.org/pdf/1912.02781v2)。

固定[cifar.py](https://github.com/google-research/augmix/blob/9b9824c7c19bf7e72df2d085d97b99b3bfb00ba4/cifar.py#L184)完整路线返回base view及两个独立增强混合view，拼成3B后一次train-mode网络调用。CE只用clean logits，另加系数12的三路softmax-JSD；源码没有冻结旧clean预测的目标或显式detach该分支。clean也只是相对AugMix操作，前面仍有常规crop/flip。因共享参数和一致性项仍可推动clean输出，主监督是软目标，不是固定E–G响应/幅度约束。

该代码的`--no-jsd`返回一个混合增强view并在其上算CE，完整路线则在clean view算CE。故开关同时改变监督view、样本工作量和JSD，不能把该固定实现当同view、同计算的纯JSD因果对照，也不能倒推它就是论文全部原跑的提交。原表4 no-JSD13.1/full11.2收益保留，归因范围受限。[同一固定训练路线](https://github.com/google-research/augmix/blob/9b9824c7c19bf7e72df2d085d97b99b3bfb00ba4/cifar.py#L205)。

生成器含多随机链、Dirichlet混合及Beta与原图混合。代码/论文的m权重方向互换在对称Beta下可分布相容，却不代表同seed逐样本相同。没有将它当自由E iid高斯的实现。原ImageNet论文用180epochs，固定[imagenet.py](https://github.com/google-research/augmix/blob/9b9824c7c19bf7e72df2d085d97b99b3bfb00ba4/imagenet.py#L58)默认90；README另给65.3mCE checkpoint，均不覆盖原表2结果或证明等计算收益。[实现审查](../../logs/c010_clean_anchor_consistency_primary_JSON_20261109_v1/implementation_audit.json)。

## Mean Teacher：EMA目标不是干净标签或冻结原模型

原表1 SVHN250标签/73257图、10次运行，Π9.69±0.92对MT4.35±0.50。表2全标签CIFAR、4次运行，监督5.82±0.15对MT5.94±0.15：点估计回退，误差范围重叠，不说显著损害。Fig4还显示已有augmentation时额外input noise无益，EMA/consistency权重越过适用区间迅速变差。表1注记作者自训模型均用EMA权重评估；不把这些比较说成EMA推理对raw权重的单因素等计算试验。[原论文](https://arxiv.org/pdf/1703.01780v6)。

[官方PyTorch main](https://github.com/CuriousAI/mean-teacher/blob/546348ff863c998c26be4339021425df973b4a36/pytorch/main.py#L210)用两份分别随机变换的输入，分类监督在student view上，教师logits detach、只优化student，再做参数EMA。它没有单独字面无扰动监督分支，教师也不是GT或固定E9输出。源码warm-start alpha会随global_step限制，不是从第一步机械使用0.999。两个create_model调用不自动证明逐位相同初始化；resume还分别恢复student/EMA状态。两模型均train()，EMA循环只遍历parameters，BN等buffer的政策不可省略或误称全部状态EMA。

官方README区分ConvNet用TF、残差网络用PyTorch；不能拿一个通路的成本覆盖全部原表。固定[TF model](https://github.com/CuriousAI/mean-teacher/blob/546348ff863c998c26be4339021425df973b4a36/tensorflow/mean_teacher/model.py#L335)含initialization、primary、secondary、EMA塔；训练抓取同时包含Π和MT指标，因此secondary亦参与日志计算。EMA scope只捕获trainable变量，teacher输出stop_gradient；原运行调度/精确内核成本未测，不从图文字冒称复现。历史PyTorch含async/volatile等旧API，仅按文本审查，未改造执行。

## 全部成本与当前E/G迁移判决

AugMix完整参考代码是一次3B调用、3份输入等价工作及图、两份增强、三份softmax/KL和clean CE；一次API调用不等于一个baseline样本成本，也不自动等于实测3倍RSS/耗时。no-JSD是一次B增强CE。[固定源](https://github.com/google-research/augmix/blob/9b9824c7c19bf7e72df2d085d97b99b3bfb00ba4/cifar.py#L205)。

Mean Teacher PyTorch是student＋teacher两前向、一student反传/更新和逐步参数EMA；另有两份增强、teacher RNG/BN、两模型评估/checkpoint状态。TF记录路径还有secondary与一次性初始化，不能省略。若照搬当前156042224坐标的完整FP32 joint teacher，单新增参数就有624168896字节，尚未计buffer、激活、RNG或checkpoint；G-only共享方案代价未知且已是新方法，而非原生默认。没有teacher optimizer不等于免费。[完整代价](../../logs/c010_clean_anchor_consistency_primary_JSON_20261109_v1/cost_and_transfer_verdict.json)。

本系统原G读预测E x0，不是“训练干净E/测试预测E”的字面失配。两篇的分类softmax/JSD/EMA目标不能直接套到141维G场、51维E与原九项几何单位；softmax运动坐标会发明非原生概率对象，原9项、sem、mask、AA/face统计都必须保留。class标签对图像扰动近似不变，不证明表达条件的任意坐标偏移不改变正确G条件目标，也不证明EMA整joint只改变接收器鲁棒性：它同时改变E、共享音频、私有HuBERT与G参数。

保留一个可证伪假说：**先独立认证某类native自由E变换仅改变nuisance、在给定X_G/audio/time/provided U时保留目标，再考虑保留原生未扰动9项监督的连续场一致性。** 若低响应来自忽略有用E、缩幅、姿态/表情/自然度/协调回退或完整成本超收益，就被否决。现在没有该nuisance law、方向/尺度、continuous目标/teacher/EMA-buffer策略与训练预算，不复制12、0.999或prefix0.02，不准入实现或训练。

## 减少的不确定性、保留与唯一下一

本轮从原始数据与固定代码区分了soft clean监督、冻结锚、EMA教师和实际noisy监督view；保留正/负结果及路由/状态/样本计算成本，排除“只加一致性就保证保留原幅度/协调”的免费推论。原论文动作姿态、幅度、表情、自然度及E–G协调未提供当前证据；本轮这些质量仍NOT_MEASURED/NOT_ESTABLISHED。

文献下载另计：初始source copy16.453秒，补充文件获取另记；首AugMix4MiB副本失败，后续header断言也失败，最终实际6.58MB副本SHA183541…与响应ETag字符串337c924…不同，后者不作为已验证文件SHA。失败回执、HEAD、实际字节与PDF版本/视觉检查分别保留；没有调查或捏造差异原因。UTF8文本/清单已写入后的GBK控制台打印错误也保留，不把它误称PDF内容丢失。[获取限制](../../logs/c010_clean_anchor_consistency_primary_JSON_20261109_v1/acquisition_limitations.json)。这些是公开源/文档协调，不是继续v83准备、LAN传输或研究预算扩容。

I/AT各755更新、v5退化1115/1039/1268、六比较17340成本/30核心/all REGRESSION_STOP、H_P_DEFICIT_ONLY=false及原neural最终RNG/flags、IO11/observer、旧32MiB/180s/helper identity、v79/v83的全部STOP/unknown/raw null保持。341条前序绑定复核；未读研究数组/封存输出、未改用户代码/默认推理/Git，0 LAN命令、0训练、新研究预算未发。

唯一下一为**ONE_JOINT_BRIDGE_TARGET_PRESERVING_CONSISTENCY_REVIEW**：仅冻结joint Gaussian桥源和手工分析，检验“同一G训练标签能配给两份E扰动”是否足以推出最优receiver应逐点不变；给条件nuisance充分准则、正例及保留X_G/audio/time/known的有用条件反例。区分训练对标签合法性与条件目标不变，不重做v77残差来源、v80donor或v81Hessian，不模拟/AD/载荷/模型/远端/实现/训练/新预算，不重启v79/v83。[唯一下一](../../logs/c010_clean_anchor_consistency_primary_JSON_20261109_v1/next_single_unit.json)。
