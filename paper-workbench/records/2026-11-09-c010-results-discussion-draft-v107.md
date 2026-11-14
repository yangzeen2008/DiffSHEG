# C-010 结果与讨论 v107：共同裁剪的影响不被历史 Adam 普遍抵消

2026-11-09。完成 ONE_CLIPPED_ADAM_MODAL_SCALAR_RESPONSE_SCREEN，接续[v106](2026-11-09-c010-results-discussion-draft-v106.md)。[证据入口](../../logs/c010_clipped_Adam_modal_scalar_JSON_20261109_v1/final_state.json)、[四官方固定blob](../../logs/c010_clipped_Adam_modal_scalar_JSON_20261109_v1/official_source_manifest.json)、[公式与条件](../../logs/c010_clipped_Adam_modal_scalar_JSON_20261109_v1/exact_response_and_invariance.json)、[有限反例](../../logs/c010_clipped_Adam_modal_scalar_JSON_20261109_v1/finite_history_counterexample.json)。本轮源码与手工代数，不运行Torch/优化器、数值公式、数组、AD或远端研究。

## 结论与增量

**H_ISOLATION=false：固定聚合后的G私有原始梯度、参数与历史Adam状态，仅改变非G梯度范数，也能经共同clip标量改变G下一步公式位移，甚至改变符号。** 本轮保留clip的1e−6和Adam的eps，并构造可由原零状态到达、step1510的同一历史，避免任意拼接不可能的m/v。

这是v106选定的隔离命题的反证。共同裁剪路径本身早在[E140基础审计](2026-09-27-training-foundation-audit.md)中记录，本轮不重新发现它，不重做活动1/冻结100的CPU例。旧[E64](2026-10-27-c010-E64-noise-Adam-readout.md)比较不同完整梯度、且均未触发clip；[C32](2026-10-25-c010-c32-block-spectrum-and-Adam.md)比较fresh-Adam白化；它们均不是当前固定g_G/历史m,v、仅改变另一块范数的对照。本轮没有据此重开E140隔离、C32白化、旧投影或I/AT训练。

## 1. 官方固定实现与项目调用身份

从官方PyTorch仓库版本目录取得blob身份，再按blob取回内容并验证Git对象SHA-1；四份全部匹配。此处的固定对象是文件blob，不把可变tag字符串单独当永久身份。

| 版本/文件 | Git blob SHA-1 |
|---|---|
| 2.7.1 clip_grad.py | 976dceaccf52db0481d24329f97dad05a839c1fe |
| 2.7.1 adam.py | 9623236f47d0506903c5fef686467cda59a1464a |
| 2.1.0 clip_grad.py | 293261db70d20ffd0c06647f2eecbd125f29e100 |
| 2.1.0 adam.py | cf015b2bec16439a17af1d66662a866e1fa10b2e |

两版本clip在所有非None梯度的共同范数上生成同一个clamp后系数，含分母常数1e−6。2.7.1把求范数与乘系数拆成helper，2.1.0在原函数内完成；这不改变下面的实数标量关系。[官方2.7.1 clip](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/nn/utils/clip_grad.py)、[官方2.1.0 clip](https://github.com/pytorch/pytorch/blob/v2.1.0/torch/nn/utils/clip_grad.py)。

两份Adam源的普通实参数、非AMSGrad、无weight decay、非maximize路径均按历史一/二阶矩与当前梯度构成更新；标量和foreach路径的实数算法语义一致。默认betas=(0.9,0.999)、eps=1e−8，项目构造只显式给lr；**从checkpoint恢复的组配置仍须以其实际身份为准**。[官方2.7.1 Adam](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/optim/adam.py)、[官方2.1.0 Adam](https://github.com/pytorch/pytorch/blob/v2.1.0/torch/optim/adam.py)。

冻结项目Trainer179–181对network.parameters()共同clip0.5；564–574在反传/累积完成后对整encoder裁剪再step；965构造整encoder的Adam。I/AT配对平均先于clip/Adam仍以其已完成运行记录为证，不把通用Trainer当专用worker运行证明。未导入本机Torch、读取checkpoint或连接LAN；未认证原进程最终foreach/fused/capturable/AMP/编译flags。fused设备kernel的逐操作舍入未在本轮复核，**两个版本算法关系一致不是CUDA逐位等价证书**；既有原neural最终flags未知不回填。

## 2. 固定G梯度、只改变另一块范数的精确响应

参数集合按互不重叠的私有G块与其余块分开；其余包含E私有及shared参数，不把“非G”偷换成纯E损失。所有梯度已完成原微批累积/双分支平均。固定G梯度向量g_G，令r为其余参与clip的梯度范数，δ_c=10^−6，C=0.5：

`N(r)=sqrt(||g_G||²+r²)`，`c(r)=min(1,C/(N(r)+δ_c))`。

每个G坐标的原始梯度g不随r改变，clip后为c·g。参数、当前m/v/step与超参均固定；本节条件为有限实梯度、lr>0、0<β1,β2<1、v≥0、无weight decay、amsgrad=false、maximize=false。改变其它优化器选项须重新代入，不静默套本式。对旧step n和下一步T=n+1，定义

`a=β1 m`，`b=(1−β1)g`，`p=β2 v`，`q=(1−β2)g²`，

`e=eps·sqrt(1−β2^T)`，`K=lr·sqrt(1−β2^T)/(1−β1^T)>0`。

则参数公式位移精确为

`d(c)=−K (a+b c)/(sqrt(p+q c²)+e)`。

这里只改本次共同clip系数，没有把旧m/v同时乘c/c²；后者是另一干预。eps保留于分母，bias correction的step也没有重置。这个实数表达不模拟FP32范数规约、lerp、平方/开方、参数加法舍入。

对于两个可达c1,c2，G某坐标位移相等的**充要条件**是

`(a+b c1)(sqrt(p+q c2²)+e)=(a+b c2)(sqrt(p+q c1²)+e)`。

须逐G坐标成立，才能说整个G位移相同。不能由总范数、裁剪系数接近、原梯度余弦或整网Adam方向L2单独得到这个结论。

当g≠0、c>0时，令D=p+q c²>0，有

`d'(c)=−K [b p−a q c+b e sqrt(D)]/[sqrt(D)(sqrt(D)+e)²]`。

因此局部一阶不敏感要求方括号为零；它可能只在孤立c点成立，不认证有限c差为零。clip激活且N>0时另有

`dc/dr=−C r/[N(N+δ_c)²]`。

r=0的一阶导数为零，不排除从0到有限r的变化；不裁剪的平坦区c恒1则当前路径确为零。标量变化对各G坐标的历史响应不同，G向量不必只是统一伸缩。

## 3. fresh/零梯度/历史状态的边界

- 两案共同clip系数相同，当前G位移相同；包括两案均处于未裁剪区。不是所有不同r必有不同c。
- g=0时，该坐标b=q=0，当前d不依赖c；m非零仍可产生历史动量位移。“当前梯度零”不是“参数不动”。若p.grad为None，则Torch不把它当零梯度tensor推进step；这两种状态不能混同。
- 真正fresh首步m=v=0时，`d(c)=−lr·c g/(c|g|+eps)`。eps=0且g≠0才精确得到−lr·sign(g)；实际正eps时只能在eps远小于c|g|的条件下近似抵消。eps对应的误差比例为eps/(c|g|+eps)，未测实际坐标所以不填比例。
- 更一般地，g≠0时，在c的开放区间上精确恒定要求上述导数分子处处零。eps=0的实数式要求a=p=0。eps>0且p>0时，sqrt(p+q c²)严格弯曲，不能与线性项处处抵消；p=0仅有特殊代数条件a=b e/sqrt(q)。对从零状态经有限标准Adam梯度历史到达的状态，β2>0且v=0意味着该坐标过去梯度全0、因而m=0；故这一正eps特例在g≠0时不可由该历史实现。这不排除某一对c的偶然相等或浮点舍入后相等。
- 若历史项主导，响应可能很小或方向更稳定；不能把强clip系数直接解释成G有效学习率同倍缩小。反之，当前项和历史项相反时，改变c可以跨过一阶矩的零点。需要真实分块m/v与g，不能从全局范数推断哪个情形发生。

这些是接口条件及参考极限，不是让实际训练关闭eps、重置moments或改变clip的建议。

## 4. 可到达step1510历史的有限符号反例

以下为手工精确构造，未运行优化器或迭代。只取一个G坐标及一个非G坐标，betas取上述默认值、eps=1e−8、lr>0，当前两案保持同一G参数、m/v和step。共同历史从零状态开始：前1509步显式零梯度tensor；第1510步G梯度−1/3、非G0。前者让step正常前进，后者范数1/3小于0.5−δ_c、所以未裁剪。于是旧step1510、`m=−1/30`、`v=1/9000`，均由合法历史精确到达，而非任意指定。

当前两案G原始梯度均为+1，非G原始梯度分别0与sqrt(24)。共同范数分别1与5，因此

`c_A=0.5/(1+δ_c)>0.3`，`c_B=0.5/(5+δ_c)<0.3`。

G新一阶矩为

`m_new(c)=−3/100+c/10`。

所以m_new(c_A)>0、m_new(c_B)<0。新二阶矩、bias correction及含正eps的分母都严格正，于是`d(c_A)<0`、`d(c_B)>0`。**只有非G范数变动，G下一步公式位移已经异号。** 1e−6、eps、旧step及两阶moment都未省略；不是fresh首步例。

这是实数算法层面的存在反例，不是实际E9的m/v、梯度、神经损失可达性或755步历史回放。零历史是构造合法Adam状态的手段，不声称真实E9经历过它。当前网络中能否仅改变非G梯度而保持g_G不变，需要新的受控对象；改变E参数、loss或输入通常还会改变共享/G路径，不能当作这里的单中介对照。

## 5. 实际证据仍缺什么，以及如何结束这条筛查

[旧I/AT v2](2026-11-07-c010-antithetic-v2-real-variance-readout.md)确有同父点/固定batch六份平均梯度的强clip。其已存readout另有六个系数、整网Adam方向L2与方差、源step1510/公式step1511。它没有当前所需的G/非G分块范数、G坐标m/v与受控d(c)差；本轮只核对这些明确JSON字段，未读4993351168字节的八份梯度、完整moments或权重。旧源数值、计数、STOP和质量结论保留。

实际未知不能用本反例补上：H3在该父点是否大小可观、哪些G坐标接近符号阈值、不同c是否改变G方向、是否传播到物理姿态/幅度/表情/自然度/协调。参数位移存在差异也可能有益、无关或有害；没有物理纠错方向证据便不能开分组clip训练。本轮完成了隔离命题，不继续展开更多任意Adam toy或一般更新偏差证明。

## 成本、状态与唯一下一

1044条继承绑定（1004+40，重复保留）、四官方Git blob及项目冻结源核验。模型/数组/权重/AD/模拟/数值Adam执行/新统计/更新/远端研究均0；研究计算、实验准备、LAN传输各0秒。官方源码的网络获取、本地source/元数据SHA、手工推导和文档写回非零，单独记为文献/源码准备与协调，整轮wall未完整计量。首次GitHub blob调用错用sha字段、schema拒绝且无内容；随后按blob_sha成功，拒绝回执保留。一次目录输出过大及部分文本截断不作为未读内容的证据，后续按精确函数/行定位。

I/AT各755，v5回归1115/1039/1268、六比较17340 costs/30core、全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原九项FM1000、Gvel1000/tail250/acc500/jerk100、Evel1000/acc500/jerk100、Huber100、192分母/mask/known U与原推理不改；已有pose/幅度/表情/world-hand实测不被本轮NOT_MEASURED覆盖。naturalness未测、coordination未建立、原neural最后RNG/flags、IO11/observer、旧资源/退出/身份与v79/v83全部未知计数保留。旧3小时余额不变新批次，未改默认推理/优化器/Git或操作其它服务器。

**唯一下一 ONE_EXISTING_OPEN_GRADIENT_MODAL_CLIP_COUNTERFACTUAL_UNIT**：只针对v2已合法保存的8份梯度/六种原平均及父Adam1510，先用合法元数据确认精确输入、开放资格、实际源/布局、主机身份与原资源限制，判断能否无新模型/VJP/更新地流式得到固定g_G、同m/v、只替换共同clip标量的G公式对照。一个单元内完成排重与完整有界合同；若现有授权和上限允许，必要实现/受影响验证与一次执行须作为同一工作单元续接，不拆无限准备版本；否则记录明确拒绝/解除条件并转独立分析，不重复同阻塞。

必须在任何研究计算前冻结全六种平均而非事后选梯度、反事实标量规则、全G报告/数值精度、样本/零更新、质量含义、全部IO/内存/时限、准备/传输、STOP/恢复/退出；不能借旧AT同batch再做VJP、读封存输出、复活旧owner/claim/预算或只因有保存文件就越过身份/资源门。计算仍仅可在192.168.50.158，当前不激活任何远端/研究预算；本轮active_run=false、preparation_queue=false、new_budget=false。这个下一单元只测优化器中介，不把它当动作质量候选或新训练授权。
