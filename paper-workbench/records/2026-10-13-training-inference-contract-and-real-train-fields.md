# R-2026-10-13-105：训练/推理契约与真实训练字段补齐

关联 **E-263 / D-216**，承接[E262残余动作与预览](2026-10-13-open-validation-residuals-and-previews.md)。本轮在CPU执行真实生产前缀、时间权重和旋转统计函数，读取原固定64条train缓存；没有调用学习网络、加载研究权重、GPU计算或优化器更新，没有读取封存预测。本记录是作者自检，不是独立复核或质量准入。

## 实际结论

没有发现CFM时间方向、首窗可见GT或训练归一化的明显错位。训练目标为noise−data，RK4从t=1向0积分，二者时间嵌入均乘1000。对实际训练bank的64窗，动作/面部标准化来源与当前E9配置一致；反归一化最大元素误差分别7.39822394458e-08和3.61287404438e-08，远低于预先规定的1e−6数值容差。它们是输入/算式检查，不是网络学习效果证明。

真实生产函数`make_training_prefix_condition`、`prediction_frame_mask`、`future_derivative_mask`、`anchor_known_prefix`在64条实际train目标上执行。固定seed263123下，原0.2无历史概率的混合样本恰有12条cold、52条conditional；这是一次随机实现，不要求恰等于期望比例，也不据此修改概率。另以p=1/p=0覆盖冷/有前缀两种极端，作为诊断条件，不修改生产配置。

| 契约 | 冷首窗 | 有20帧前缀 |
|---|---|---|
| 模型可见前缀 | 全零、全假mask；训练和推理一致 | 0–19帧的GT加0.02标准化噪声；未来GT不可见 |
| 向量场/x0直接预测监督 | 全34帧 | 20–33，共14帧 |
| 1/2/3阶导数支持 | 33/32/31个stencil | 各14个，以生成端点为准，包含1/2/3个跨边界stencil |
| 本轮实际anchor Jacobian | 自由通道为1 | 已知通道为0、自由通道为1 |
| 连续推理提交 | 第一窗0–29，共30帧 | 20–29，共10帧；下一历史取10–29 |

anchor Jacobian只针对前缀张量工具函数，不是学习网络参数梯度。代码直接调用原函数，没有模拟编码器/采样器或回调替代真实网络。学习网络本轮没有运行，因此真实梯度科学复核仍为0/2。

## 两个明确的训练/推理差距

原训练条件为80% GT-known20（加0.02归一化噪声）和20% cold；实际16窗推理链为1窗cold与15窗自身生成历史。这不仅是cold出现频率20%与6.25%的差异，更涉及条件噪声分布和历史累积误差；不能用这两个比例推导故障率或因果贡献。原函数保证未知未来标签不进入可见prefix，但不保证训练GT历史能覆盖推理自生成历史。

conditional直接监督14帧，其中4帧lookahead占等权预测帧4/14=28.57%；推理不直接提交这些帧，但网络使用整34帧条件，lookahead仍可能影响提交帧。按当前时间权重，条件导数支持的前3个stencil权重8、其余11个权重2，总46；末4帧端点权重8，占8/46=17.39%。这只是conditional时间权重份额，不能称为全部最终损失/梯度占比；关节权重、topk尾部项、样本归一化及损失系数另有作用。cold时间权重仍使用原配置的固定第20帧邻域；未把conditional份额冒充cold或整批份额。

这些配置差距是已有设计，不是本轮确认的新bug。当前证据不足以更改lookahead、历史概率、损失系数或采样步数，更不能按已见val误差挑新的参数。

## 发现并补齐了实际输入缺口

之前的16字段输入包用于推理，缺少正式训练loader原9字段中的pose/word/emo/sem等。当前配置`sem_rep=sem`，trainer的x0 Huber项把target/prediction乘`in_sem+1`；若直接用旧输入包复核完整训练损失，会遗漏该条件。

本轮按E175已经冻结的四来源和64个原cache索引，只读原train LMDB。每条原始payload的SHA/字节数在pickle读取前与旧data card核对，九字段原dtype/shape核对；动作、面部、audio/Mel与speaker转成原loader类型后，与旧bank逐位相同。额外字段单独发布，不改旧NPZ，随后重新读取64条原payload核对全部四个补充字段。不是重建数据集或伪造零sem。

| 新补充字段 | 形状 | 类型 |
|---|---|---|
| pose | 4×16×34×141 | float32 |
| word | 4×16×1 | int32 |
| emo | 4×16×1 | int32 |
| sem | 4×16×34 | float32 |

实际sem全2176帧非零，范围0.100000001–1.000000000，故x0项中的乘数约1.1–2.0。这里证明选定原缓存字段身份，未从原语义文本重新推导注释正确性；9.77GB完整数据库没有重新做整文件SHA，身份范围为旧manifest+稳定stat/事务号+指定64条payload SHA。数据包缺项已解决，完整网络损失尚未执行，不能把输入完备写成梯度通过。

## 下一项真实网络复核要保留的规则

真实联合模型将表达状态重构后`detach`再条件化姿态。纯姿态目标到表达支路参数的梯度可以为零；联合目标中的表达分支需靠自身损失复核。不能把“所有参数都必须非零”当统一验收标准。

模型含BatchNorm与Dropout。没有optimizer.step仍可能改变train-mode BN运行buffer；真实配对复核必须明确模式、固定RNG，从同一buffer起点运行普通图与重算图，记录并恢复所有buffer。`trainer.update`默认会step，后续诊断应直接调用forward/backward_G并提取梯度，不能误用默认update。

[下一项设计](../../logs/e263_training_inference_contract_20261013_r2/next_real_gradient_review_design_v1.json)已绑定源码、原bank及补充字段，先覆盖四来源第一窗的cold/known20完整联合CFM目标。真实权重需要重新核验，运行实现与预算仍未准入；单次CFM诊断也不能替代原完整RK4/滚动图梯度门槛。当前默认RK4/50、训练NO_GO、formal_margin=NOT_SET。

## 执行记录与失败保留

CPU契约审计1.922秒，观测峰值RSS467529728字节；字段恢复与二次源复核0.313秒。时间/RSS为观测预算检查，非OS硬限制保证。

初版在AST源定位时匹配了trainer和AverageMeter两个`update`，未发布audit；原脚本/冻结协议保留于[E263初次失败记录](../../logs/e263_training_inference_contract_20261013/failed_attempt_v1.json)。r2指定DDPMTrainer_beat类，并直接加载真实BVH layout叶模块，避免dataset包初始化触发无关重依赖。r2实际完成全部数值检查；生产模型/训练器/工具源码未修改。

原件：[冻结CPU协议](../../logs/e263_training_inference_contract_20261013_r2/protocol_v1.json)、[真实工具函数审计](../../logs/e263_training_inference_contract_20261013_r2/audit_v1.json)、[源函数与行号](../../logs/e263_training_inference_contract_20261013_r2/source_evidence_v1.json)、[字段恢复协议](../../logs/e263_training_inference_contract_20261013_r2/train_fields_protocol_v1.json)、[64条原字段回执](../../logs/e263_training_inference_contract_20261013_r2/train_fields_receipt_v1.json)、[补充输入NPZ](../../logs/e263_training_inference_contract_20261013_r2/train_supplement_v1.npz)。
