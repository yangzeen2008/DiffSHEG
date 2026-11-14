# C-010 结果与讨论 v191

2026-11-10；承接[v190](2026-11-10-c010-results-discussion-draft-v190.md)。**源码/已登记输入头证明这是混合精度通路：target及aa_mean/aa_std均FP32，反归一化乘加先执行，Torch随后才double；FK和D2/RMS的双精度不能证明前段模型/乘加/梯度为FP64。两条指标源码的目标、单位、RHand和12个free D2样本一致。** 固定零根骨架另给右手逐坐标理想上界约1.43235745m、全部节点约1.67774431m，仅适用于理想正交旋转，不是候选实际值或浮点FK误差界。

## 完成的源与输入证据

11个必要函数的源码/AST/行号/SHA、固定骨架registry及private prefix/rotation/layout/serializer来源绑定。只运行源/元数据审计，不调用这些函数作模型或FK评分。原合法loss_labels_v1.npz按登记SHA读取archive字节，**仅解释7个NPY头，不解码数组值**；target形状100×34×192、aa_mean/aa_std均141维，三者descr均`<f4`；sem及face统计量也是f4，indices为i8。读取的是已注册开发输入，不是封存候选输出或权重。

| 阶段 | 源码及头信息支持的结论 | 仍未测的内容 |
|---|---|---|
| native模型、实际FP32位移/参数 | 沿用原native FP32合同 | 候选本轮没有重跑dtype trace |
| 归一化→物理轴角 | `(value*sigma+mean)`先执行；统计量头为FP32 | 不得声称乘加因后续double而成为FP64 |
| Torch几何 | 对同一乘加结果`.double()`后，aa.float64守门；offset/identity/zero/basis显式float64 | 不能据此证明前段导数/舍入准确 |
| NumPy/SciPy几何 | physical先乘加、转NumPy，FK再装入默认双精度local/pos容器 | 候选Torch/SciPy实际parity没有补测 |
| D2/RMS/abs | 两条源码同目标、同RHand、同dt和相同12样本支持；几何数据通路为FP64 | 浮点差分/求和/sqrt误差界尚未建立 |

NumPy1.26的构造与累加语义用原始官方文档核验：[zeros默认float64](https://numpy.org/doc/1.26/reference/generated/numpy.zeros.html)、[eye的dtype默认float](https://numpy.org/doc/1.26/reference/generated/numpy.eye.html)、[mean浮点输入默认沿用输入精度](https://numpy.org/doc/1.26/reference/generated/numpy.mean.html)。[diff文档](https://numpy.org/doc/1.26/reference/generated/numpy.diff.html)说明高阶差分递归执行相邻差。PyTorch2.7 double网页本次未能访问，未据其作额外证明，使用原代码的aa.float64入口守门与显式容器类型。

这些是**源构造/头信息**证据，不是本轮实际候选运行态probe。特别是，双精度物理指标保留了前段输出/反归一化已经产生的舍入，不会将其自动撤销。这个边界使“指标用FP64，所以参数一阶—有限差一定是曲率”不成立；但没有测出舍入贡献占比。

## 支持与目标的逐段同一

Torch成本使用`diff2(pp[:,RightHand])[20:]/(1/15)²`；有限NumPy成本使用`diff2(p[:,RightHand])/(1/15)²`后`arange(32)>=20`。两者取12个D2结果、14个贡献位置帧20..33，位置3坐标同源映射，目标由同一prefix/GT分支经同一物理乘加构造。RMS是平方3坐标加和后对12样本平均再开方，最终取预测RMS与目标RMS之差的绝对值，单位m/s²；不是world-vector残差RMS。

因此，登记代码路径中的12/14支持、目标或单位错配不能被未经证据地拿来解释该门失败。若要声称实际候选有运行态错配，仍需直接证据。本轮没有重测已关闭半候选。

## 固定骨架理想坐标幅值包络

原registry `val_chain_00000`共88节点，root_policy=fixed_zero_unmodeled_identity、offset为cm；两个FK都令根位置为0，忽略根translation channels，不加根offset，非建模局部旋转为identity，C仅为带符号坐标置换。

对理想正交旋转，`p_i=p_parent+R_parent*(offset_i/100)`，于是每坐标绝对值≤位置2-norm≤祖先链offset的2-norm之和/100≤offset的L1-norm之和/100。无需任何姿态/位置输出数组，也不依赖候选动作幅度。右手为节点13，祖先链8个非根节点；Float与80位有向Decimal累加固定结构：

| 包络 | Float区间（m） |
|---|---|
| 右手各坐标M | [1.4323574499999985,1.4323574500000018] |
| 全88节点各坐标统一M | [1.6777443099999967,1.6777443100000033] |

骨长链及每节点包络都保留。这是保守的**理想固定根几何上界**；不是实际候选坐标最大值、矩阵浮点正交性界或浮点FK累积误差界，也不覆盖启用根平移的avatar/原动作。它为后续“若输入坐标受M约束”的纯D2/RMS浮点分析提供有来源的尺度，不自动把该条件变成候选实测。

## 不确定性、全部代价和收束

本轮明确减少了三项不确定性：数据统计dtype已由合法输入头确认；两条指标的精度分界/支持/目标源码已匹配；理想固定骨架M可从合法结构元数据资格取得。保留候选actual dtype/parity、浮点FK/三角函数/矩阵误差、参数梯度/前段舍入/非线性及全路径分支未知。没有新动作质量，不把源/CPU成功当质量：旧306的181改善/0resolved退化/3非零未分辨/122不变及1raw pose8增加、唯一半候选关闭保持。

只固定192.168.50.158主机/账户/指纹。3源hash审查/6gate/5scope负fixture先通过，新30whole/15worker/15退出、soft12预留3，CPU1/RSS256MiB/input4MiB/output总单1MiB/family32GiB/RAM16disk48/准备180秒分计、max2family/先journal。whole **3.329秒**、worker **1.015秒**、退出读回 **1.188秒**、准备传输 **2.765秒**；输入JSON/archive字节1031912、RSS采样峰/最终24399872/24399872 bytes、worker family峰18851619794、external峰18851558027 bytes分别记录，completion前输出136811、全部回读137533 bytes。协调/源码审查/官方文献核验/实现/发布未全计时，非零。0模型/AD新dot/数组值/FK/FD/候选/优化/训练持久更新。

当前Python RNG未变，无numeric modules，资源PASS，native双0/no强停/noalive/全部输出SHA；5150继承绑定逐字保留。I/AT负结果/讨论v5、旧闭域/权重SHA/STOP/claim/全部未知计数不变；不回填v188及原neural最终RNG/flags未知，自然度NOT_MEASURED、协调NOT_ESTABLISHED。无默认推理/用户改动/Git/其它服务器操作，无活跃worker或准备队列/余额。

## 唯一下一步

`WARM_D2_HELD_COORDINATE_FP64_DIFF_RMS_ROUNDING_CONDITIONAL_CERTIFICATE_OR_CLOSE`：用本次源算子图和M尺度，独立核验**固定坐标输入条件下FP64 diff2/RMS的算术舍入是否足以解释短缺**。先给出可信原始数值分析来源或自包含舍入推导，冻结unit roundoff、round-to-nearest/basic-op及sqrt、下溢/溢出和保守操作计数；不能将理想M当候选literal FK实测。Float80Decimal给误差上界，必要时使用已发布非零raw/target RMS下界控制sqrt敏感性，比较原余项/guard；得到该条件性局部算术解释的否证或明确UNKNOWN，绝不据此归因为曲率。

前段FP32反归一化/网络/AD、FK输入及候选lane误差仍独立未知。任何数值计算只固定.158另冻<=30whole/15worker/15exit原资源完整合同，0模型数组FKFD候选/训练，不修失败worker或重开关闭质量路线；本轮不发下一预算。

证据：[源/头与理想包络证书](../../logs/c010_D2_dtype_envelope_CPU_20261110_v1/readback/scalar_certificate.json)、[AST源码审查](../../logs/c010_D2_dtype_envelope_CPU_20261110_v1/source_dtype_support_audit.json)、[输入头资格](../../logs/c010_D2_dtype_envelope_CPU_20261110_v1/readback/source_qualification.json)、[完整单元结果](../../logs/c010_D2_dtype_envelope_CPU_20261110_v1/readback/result.json)、[全部代价](../../logs/c010_D2_dtype_envelope_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_D2_dtype_envelope_complete_JSON_20261110_v1/final_state.json)。
