# C-010 结果与讨论 v76：级联条件增强有原生收益，也有退化；不能等同FM的E残差

2026-11-09，完成[v75](2026-11-09-c010-results-discussion-draft-v75.md)冻结的最多两方法原始文献核验：CDM与Imagen。两份原PDF、两份官方项目页已按字节/SHA固定，相关表格/曲线/伪代码整页渲染后目视核对。**保留“G对自由E条件扰动的局部鲁棒性可能改善”的可证伪迁移假说；不准入实现、推理加噪或训练。** 原文不证明本系统存在同一种失配，也不证明姿态、幅度、表情、协调、自然度联合改善。

本轮来源入口：[下载与SHA](../../logs/c010_conditioning_augmentation_primary_JSON_20261109_v1/primary_source_downloads.json)、[原生结果与代价](../../logs/c010_conditioning_augmentation_primary_JSON_20261109_v1/native_evidence_and_costs.json)、[官方实现可得性](../../logs/c010_conditioning_augmentation_primary_JSON_20261109_v1/official_source_status.json)。作者分数均记AUTHOR_REPORTED_NOT_REPRODUCED。

## 两项原方法及其反面证据

| 原方法 | 原生机制与收益 | 必须保留的退化/范围 |
|---|---|---|
| CDM，JMLR 23(47)，§3、Table3/4 | 低分辨率GT条件经高斯前向扰动，接收器另读噪声级s；可截断上游或完整生成后再扰动。Table3a生成条件下baseline的train/validation FID为1.71/2.46；truncated s=251为1.50/2.44，s=501为1.48/2.48。 | 增强并非全指标单调改善，s=501的validation FID略退；过强增强使接收器趋向忽略条件。Table3b干净训练条件随s=0→1501的train FID从0.76变1.11。§4.4高分辨率高斯噪声初试失败，改用训练期50%概率blur，推理不blur；Table4a的train/validation FID从7.26/6.42到6.18/5.57。 |
| Imagen，§2.4、Fig.A.11/A.32 | 训练随机aug_level并显式传给SR网络；推理固定该级别。A.11b训练增强的模型总体有更好的CLIP–FID曲线。 | A.11a中推理aug_level=0取得最佳FID；更大级别提供不同CLIP范围而稍损FID。正文选用[0.1,0.3]的可视结果不是无代价最优性；过强增强削弱低分辨率信号、增加对文本的依赖是作者提出的解释，未被转写为本系统因果事实。 |

CDM Table3比较的两列FID参考集不同，不把train-FID最优当validation最优或显著性。Table4最终4.88还叠加class conditioning、large batch、flip，不能把它全部归给增强。Imagen只报告曲线方向，不从图片估造精确点值，更不拿整体系统成绩当增强的单因素收益。[CDM原文](https://www.jmlr.org/papers/volume23/21-0635/21-0635.pdf)、[Imagen原文](https://imagen.research.google/paper.pdf)。

CDM官方项目页没有取得可认证的可运行方法实现；JMLR标注code的链接实际通向该项目页。Imagen官方项目页说明原方法未公开代码。CDM Algorithm1/2与Imagen Fig.A.32是本次可固定的作者算法/参考伪代码，**不是可执行官方库或Git commit**。没有用第三方复现补官方源缺口，也没有安装代码。[CDM官方项目](https://cascaded-diffusion.github.io/)、[Imagen官方项目](https://imagen.research.google/)。

## 原方法的全部相关代价并非免费

两者都需要训练接收器认识增强条件；噪声级是额外输入，不能在现有E9上临时加噪就宣称复现。CDM非截断法保留完整上游采样，增加条件前向扰动；截断法可少走上游步数，但改变上游终止分布。跨s搜索需要多次下游采样及评估；非截断法只缓存一次完整上游样本，降低的是搜索缓存需求，不是消除搜索计算。blur变体的训练与推理策略另列。

原生规模只作成本背景，不是迁移报价：CDM附录B的32→64接收器为400k训练步、batch2048、256 TPU-v3 cores；64→256为500k步、batch1024、128 TPU-v3 cores，推理100步。Imagen正文的接收器为600M/400M参数，训练设定batch2048、2.5M步及128 TPU-v4配置。CDM报告50k样本FID并用10k作模型选择，Imagen相关消融为FID-10K曲线。论文没有给可直接迁移到本机的增强增量wall/RSS/能耗证书，均不补成零。[原生代价证书](../../logs/c010_conditioning_augmentation_primary_JSON_20261109_v1/native_evidence_and_costs.json)。

## 与冻结FM的直接差别

CDM/Imagen的SR训练条件来自干净低分辨率数据的扰动，推理改为上游生成数据。本系统冻结training_losses与sample/sample_with_inpaint都调用同一个joint模型；自由G条件均为E预测的e−t f_E(e,t)，known条件才被提供的prefix替换。**H_FROZEN_G_TRAIN_CLEAN_E_TEST_PREDICTED_E=false**，范围限这个字面数据路由；不排除训练桥状态与采样轨迹、滚动prefix或E参数漂移造成其它失配。

已存在的context_noise_std=0.02只在prefix mask内扰动提供上下文，并未给自由E条件加入本次论文的噪声级输入或增强。它不是新方法，也不等于上述级联增强。[冻结路由审查](../../logs/c010_conditioning_augmentation_primary_JSON_20261109_v1/frozen_transfer_path_certificate.json)。

所以，直接移植“干净E加噪训练G”会改变训练条件来源；直接给在线预测E再加噪则是另一种迁移假说。二者需分别论证。增强后若G只是忽略E、更多依赖直接音频，也可能得到较低某项loss，却损失E–G协调或表达幅度；两篇原文都没有认证本任务的质量边界。

## 注入iid高斯，不等于完整扰动残差iid或无偏

方差保持增强可写为C_tilde=α_s C+σ_s ε，ε为独立标准高斯，故相对C的残差是(α_s−1)C+σ_s ε；即使ε独立，完整残差仍有随C变化的条件均值。模型还接收s，不能把flow时间t未经证明当作s的替代品。

本系统自由条件相对参考表达状态的残差可有偏、跨帧相关并与目标/当前桥状态相关，实际分布未测。手工反证：参考条件C*=0、native残差固定为非零−b时，任意独立VP高斯增强的条件均值仍为0，不能与该点质量分布相等。**H_VP_IID_AUGMENTATION_ALWAYS_MATCHES_NATIVE_E_RESIDUAL=false**，只是排除一般等同性；不证明E9实际有该偏差，也不排除非匹配增强作为正则化有效。[残差家族证书](../../logs/c010_conditioning_augmentation_primary_JSON_20261109_v1/residual_family_transfer_verdict.json)。

保留唯一迁移假说：在known条件不变、原完整九项及全部质量代价保留时，学习接收器对**有界且明确噪声级的自由E条件扰动**的鲁棒性，可能降低对上游预测残差的脆弱性，同时仍保留有效E信号。它需能被“只忽略E”、幅度收缩、协调退化或完整轨迹代价超过收益证伪。真实残差支撑/级别、接收器是否已补偿E偏差及完整rollout效果均未知；因此本轮不选σ、不改维度、不做增强或训练准入。

## 本轮边界与唯一下一

本轮减少了原始方法的作用位置、负结果、训练/推理级别区别、官方源码可得性和与冻结FM条件来源的歧义。来源文件下载另计，不是研究执行准备或向LAN传输。0模型/特征/权重、模拟、AD、训练、远端命令、新执行预算或默认推理修改；所有旧数据、STOP、claim、SHA、raw null及未知保持。姿态/幅度/表情/协调/自然度没有新增质量证据，旧I/AT负结果与讨论v5不改。

唯一下一为**ONE_BRIDGE_E_CONDITION_RESIDUAL_IDENTIFIABILITY_SCREEN**：在冻结训练桥与完整mask/target定义下，手工推导自由E条件残差和E场误差、flow时间t及单样本GT的精确关系，检验“这些残差可以无条件当作时间平稳iid噪声”和“单样本残差都代表可去除的预测缺陷”，区分条件不确定性与真实失配。只读来源与手工数学，不读数组、不模拟、不远端、不重试v73或训练；用该结果决定保留的增强假说是否有可解释的残差族。[下一单元](../../logs/c010_conditioning_augmentation_primary_JSON_20261109_v1/next_single_unit.json)。
