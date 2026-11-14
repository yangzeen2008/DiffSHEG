# C-010：共同下降保证不能直接穿过原Adam；不接入ConFIG训练

2026-11-08。完成[冻结的原文/源码/代数核验](../../logs/c010_primary_correction_screen_20261108_v1/next_optimizer_compatibility_question.json)。**否定的是“原始共同下降保证自动被原clip→保存Adam继承”这一充分性命题，不是证明真实E9发生有害梯度冲突，也不是证明ConFIG无效。** 本轮不接入该方法、不清零动量、不改九项系数或优化器、不启动训练。没有新增动作质量证据。

## 原始来源及保证边界

[ConFIG: Towards Conflict-free Training of Physics Informed Neural Networks，Qiang Liu、Mengyu Chu、Nils Thuerey，2408.11104v3，2025-03-24](https://arxiv.org/html/2408.11104v3)。核验§3.1–3.3、附录A.1/A.3/A.5/A.6。§3.1以归一化梯度矩阵的伪逆求等投影方向；A.1分析直接沿该方向的梯度步。A.3列出秩/最小二乘边界。A.5区分普通ConFIG接Adam与另建逐任务动量的M-ConFIG，后者不应再叠加Adam；论文中使用Adam的实验不能代替保存历史状态下的逐任务下降证明。

以下是本项目的适用性推导，不是作者宣称已为DiffSHEG给出的结论：

* 非零、相容的梯度系统可给出正内积方向；参数个数多于任务数并不自动证明当前梯度矩阵满行秩。零梯度不可能严格一阶下降；相反梯度不能同时严格下降。秩不足时伪逆仍能算出最小二乘向量，不因此保证每项内积为正。
* 等投影方程有解是该构造的充分条件，不能把方程不可解一概等同“任何共同下降方向都不存在”。数值正则、退化分支、FP32误差还须另认证；本轮没有执行作者实现。
* 正内积是局部一阶条件；有限非线性步长还需曲率/步长条件。没有把论文的原始梯度收敛论证推广到实际保存Adam或全部动作质量。

## 原冻结源码确实怎样更新

先逐SHA核对原正式[定义](../../logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/definition_v1.json)中的必要源码、原protocol/config及source_snapshot.zip。只读ZIP内的`trainers/ddpm_beat_trainer.py`文本，未读取封存测量、模型或Adam张量；该成员120369字节、SHA `f1031670b05043a06773a84b680ae143ab99b00c5e247453418649f21f395524`，与protocol一致。

| 作用 | 原源码位置 | 对此次判断的含义 |
|---|---|---|
| 原九项加权总量 | ZIP trainer `backward_G` 368–562；[完整学习端口](../../assets/c010_antithetic_learning_backend_v1.py) 374–394 | 先对完整加权标量做VJP/累积，九项adjoint核对；不是逐任务ConFIG |
| clip→step顺序 | ZIP trainer `update` 564–576、`clip_norm` 179–181；同学习端口435–445 | 全encoder联合norm裁到0.5，再且仅一次Adam step，随后zero_grad |
| 原状态恢复 | [原backend](../../utils/c010_auxiliary_bundle_real_backend_v1.py) 212–227 | 加载完整原Adam1510，认证模型/状态，只把各group LR改为2e-5；没有重置矩 |
| 原统计公式 | [components](../../assets/c010_antithetic_components_v1.py) 454–523 | 已有Adam读回明确含clip、一/二阶矩、偏差修正及epsilon；这条区别不是新发明 |

官方[PyTorch 2.7.1 clip源码](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/torch/nn/utils/clip_grad.py)的联合正标量缩放，与[Adam源码](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/torch/optim/adam.py)的一/二阶矩、逐坐标分母顺序一致。仅核对实现公式，不宣称本轮回读了远端二进制、现场param-group或E9矩数值，也不把实数代数当FP32回放。

## 直接迁移需要检查的是实际位移

设候选组合梯度为c，联合裁剪给a c，其中a=min(1,0.5/(||c||+1e-6))。对参与更新且同一step计数的坐标，在无weight decay/maximize/AMSGrad的原配置下：

    m+ = beta1 m + (1-beta1) a c
    v+ = beta2 v + (1-beta2) a² c²
    P = diag(1 / (sqrt(v+/(1-beta2^s)) + eps))
    Delta = -lr/(1-beta1^s) P m+

逐任务局部不增要求gi·Delta≤0，等价于

    beta1 gi·P m + (1-beta1) a gi·P c ≥ 0.

gi·c>0没有给出gi·P c或gi·P m的符号。P正定只保证c·P c>0，不保证任意不同的gi·P c>0。联合clip本身保持原方向，但不能消除后续逐坐标缩放或历史动量的影响；clip改变输入与历史矩的比例也会改变Adam方向。

一个足够但未认证的特例是P=pI、m=k c且p>0、k≥0，此时正内积可继承。一般情形只能检查上式的真实余量，并另控制有限步曲率。不能通过清零原状态、换优化器、把P当已知常数或另解新约束来假装完成原方案兼容性。

## 唯一固定精确核验：连同方向动量也不能排除翻号

[事前固定定义](../../logs/c010_optimizer_common_descent_audit_CPU_20261108_v1/preparation.json)和[精确结果](../../logs/c010_optimizer_common_descent_audit_CPU_20261108_v1/exact_reference_result.json)只用标准库有理数。取两项梯度

    g1=(4/50,3/50), g2=(-5/50,0).

两者等范数且不反向，理想ConFIG为c=g1+g2=(-1/50,3/50)。两项gi·c均为1/500>0；||c||<0.1，原0.5裁剪不激活。令过去1510步的组合输入恒为c，则

    m=(1-beta1^1510)c, v=(1-beta2^1510)c².

这是真正可由历史递推产生、两矩均非零且动量同方向的状态；不是读取的E9状态。下一步偏差修正后恰为m_hat=c、v_hat=c²。使用既有AdamReadout声明的beta1=.9/beta2=.999/eps=1e-8及LR2e-5，得到：

| 量 | task1 | task2 |
|---|---:|---:|
| 原始共同方向内积gi·c | 0.002 | 0.002 |
| 实际Adam位移内积gi·Delta | +3.999994000003667e-7 | −1.9999990000005e-6 |

因此第一项沿实际位移上升。对局部仿射损失，该内积就是精确有限变化；不依赖二阶项。偏差修正消去常量历史的性质也不依赖选定的两beta具体值。例子只反驳普遍保证迁移，不反驳论文全部经验结果/原始梯度理论，不估计真实E9、非线性九项或生成质量的发生率。

脚本一次原生退出0，内部0.0034678秒，5秒/1MiB界内，无Torch/NumPy/项目模块、数组、真实梯度或optimizer step。没有追加第二例、网格、真实梯度地图或接口框架。

## 权重、分组与全部成本仍有实质差别

理想归一化U(lambda_i gi)=U(gi)对正lambda成立，方向对相对系数不再与原标量和的梯度同义；最终长度仍可能随系数变化，数值epsilon另有小影响。保留九个名字不等于保持原更新或同一优化问题的解选择。对“主FM、八辅助加权总和”只保证两组的方向，也不能推出八个辅助各自下降；九任务又是另一种方向。

逐项梯度存储和额外VJP还要重新计时计存储。代码声明的N=156042224仅九份FP32向量就约5.62GB（十进制），尚不含模型、矩、图和临时量；不是当前CUDA测量或可运行证明。论文小PINN上的成本不能迁移为当前755步估时。本轮没有新神经预算或资源准入。

## 收束与唯一下一步

**拒绝凭共同下降保证直接把ConFIG接到原保存Adam。** 不继续堆梯度手术变体/反例，也不把这条局部优化缺口命名为抖动/幅度主因。原I/AT全部收益退化、五核心/2890成本、自然度NOT_MEASURED、协调NOT_ESTABLISHED和历史neural最终RNG/flags UNKNOWN保持。

下一转回已有真实学习证据，完成一次[已见收益与未见退化的可比性审计](../../logs/c010_optimizer_common_descent_audit_CPU_20261108_v1/next_seen_unseen_identification_question.json)：仅核验E092/E093、E138/E140和当前I/AT的工作台记录，判断是否已有“只改变训练暴露，其他条件匹配”的因果对照，支持把余下问题收窄为泛化，还是父点、目标、推理政策、面板不同仍混杂。旧成功须保留，不重新测量、不读封存输出，不凭“记忆可拟合”排除目标/结构问题；缺口要落到一个可判别的最小对照，不能成为自动训练许可。

本轮减少的是一个候选的迁移不确定性；没有识别真实主因或形成合格修法。完整绑定见[final_state.json](../../logs/c010_optimizer_common_descent_audit_CPU_20261108_v1/final_state.json)。
