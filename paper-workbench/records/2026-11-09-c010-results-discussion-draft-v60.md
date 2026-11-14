# C-010 结果与讨论 v60：rot6d 恒坐标速度正则不具有物理恒角速度零空间

2026-11-09，完成[v59](2026-11-09-c010-results-discussion-draft-v59.md)冻结的表示/目标审查。**H_PHYSICAL_CV_NULLSPACE=false：对有效单位rot6d列向量，绝对二阶差分在完整连续支撑上为零只允许静止；恒角速度运动仍受到正惩罚，且惩罚随转速四次方及旋转轴方向变化。** 另给出完整九项精确匹配目标时，新增该正则可产生缩幅压力的条件反例。

这些是人工解析结果，无研究数组、模型/权重、GT、梯度执行、训练、生成、评分、远端或新预算。没有实际FM质量新观测；不将该反例认作当前主要根因，也不抹掉DuoGesture原生完整方案收益。

## 来源与明确表示范围

[DuoGesture v4](https://arxiv.org/html/2605.26236v4)的IBP以decoded rot6d的绝对二阶差分为残差。上轮的dose/门控/归约未知与官方匿名镜像403仍保留，本轮不重试。

标准6D定义通过[旋转表示原作者项目页](https://zhouyisjtu.github.io/project_rotation/rotation.html)直链源码核对：[papagina/RotationContinuity，固定提交9d08729e2d3e3a0b6b04dcac902ab2fd46f32aba，tools.py:82–95](https://github.com/papagina/RotationContinuity/blob/9d08729e2d3e3a0b6b04dcac902ab2fd46f32aba/shapenet/code/tools.py#L82)。两个原始3向量经归一化/叉积成为旋转矩阵列。仅下载这一份源码文字、以base64还原精确字节，Git blob与SHA-256均核验；未执行源码。[身份清单](../../logs/c010_rot6d_physical_nullspace_JSON_20261109_v1/exact_source_byte_manifest.json)。

本轮先限定**标准有效编码**B(R)=[R e₁,R e₂]，两列单位且正交，向量化不改Frobenius范数。实际DuoGesture是否直接对未经投影的raw6d输出计算损失，仍UNKNOWN；不能把有效编码的结论直接冒称为其raw实现结论。[来源/排重](../../logs/c010_rot6d_physical_nullspace_JSON_20261109_v1/primary_and_dedup.json)。

## 零空间的精确结论

令B_k=B(R_k)，D²B_k=B_(k+1)−2B_k+B_(k−1)。若三个单位向量b₀,b₁,b₂满足b₂−2b₁+b₀=0，则：

```text
1 = ||2b₁−b₀||² = 5−4〈b₁,b₀〉
⇒ 〈b₁,b₀〉=1
⇒ b₀=b₁=b₂
```

将它分别用于rot6d的两列，得到三帧旋转相同。若所有重叠差分模板均有严格正权重，就沿完整连续支撑推出**全段旋转恒定**。语义gate为零、有效mask断开或缺少模板时，只能在相应受约束连通支撑内使用这个结论。

所以“恒坐标速度”的欧氏零空间在嵌入的旋转流形上退化为静止，并不包含一般的非零恒角速度。这没有证明这种正则作为经验平滑偏置无用；它限定了其物理解释。

## 恒角速度反例、dt与轴方向

取单位body轴u，R_k=R₀ Exp(kδ[u]×)，δ=ωΔt>0，并取总转角小于π。相邻主支body log恰为δu，物理角速度恒定，角加速度及原局部分量差分jerk均严格为零，无切口问题。

记P=[e₁,e₂]。由Rodrigues式，两侧相邻旋转相加后正弦项消失：

```text
D²B_k = −4 sin²(δ/2) R_k (I−uuᵀ)P

||D²B_k||²_F = 16 sin⁴(δ/2) (1+u₃²) > 0
```

例如绕z轴，B_k向量化为(cosθ,sinθ,0,−sinθ,cosθ,0)，得到32 sin⁴(δ/2)。即使将平方残差除以Δt⁴，固定ω、Δt→0的极限也是：

```text
ω⁴(1+u₃²)
```

而物理角加速度平方仍为零。它惩罚的是旋转矩阵列向量的向心欧氏加速度，不等同于角加速度。

相同转速下，u=e₃与u=e₁的该范数相差2倍。这是标准选取两列的嵌入各向异性，不是实测解剖学效应。固定全局左乘Q不会改变范数；本轮没有说任何坐标改变都会影响它，也不提出改成9D即可修复——即使取全矩阵，恒角速度仍会有非零欧氏二阶差分。

以上范数为六分量求和；若实现再除以6等固定常数，零集、非零反例与相对轴比例都不变。actual coordinate reduction仍须来源认证。[零空间/有限差分证书](../../logs/c010_rot6d_physical_nullspace_JSON_20261109_v1/valid_rot6d_nullspace_certificate.json)。

## 原完整九项精确匹配后，新增正则仍可推动缩幅

以下是一个合法、受限的目标相容性构造，不是假定真实训练数据就是恒角速度，也不声称有限网络/量化decoder能实现全部路径。

取原no-prefix支路和N=34帧，参数化合法同轴目标：

```text
θ_k(A)=A k/(N−1)，0<A<π
Y(A)：相应物理旋转转回原归一化AA；E保持常量
```

给定固定内部FM时间τ∈(0,1)，真实条件目标Y(A₀)为确定值，源Z与它独立，X=(1−τ)Y(A₀)+τZ。在函数空间考虑候选场h_A=(X−Y(A))/τ。它仍用原桥和原输出定义；没有新增推理GT输入。

A=A₀时，原场、clean、角运动及E目标完全匹配。按[原九项v42](2026-11-09-c010-results-discussion-draft-v42.md)与[冻结逐行证书](../../logs/c010_original_nine_population_compatibility_JSON_20261109_v1/frozen_nine_source_certificate.json)，邻域中：

- 主MSE对A−A₀有正二次项；固定sem因子的smoothL1在零附近为二次。
- 角速度匹配和最差10%平方误差为二次；top-k在这里不产生一阶尖点，因为候选误差自身已是平方。
- 同轴恒角速度族的角acc/jerk在所有A下都为零，与目标相同；E误差也为零。

因此这个构造的**完整九项**在局部为L₉(A)=K(A−A₀)²，K>0。没有删loss，也没有重新证明旧v42的纯FM全称相容性结论。

现在只在解析问题中加入固定正gate/关节权的有效rot6d绝对正则。绕z轴时P(A)=C sin⁴(A/[2(N−1)])，C>0，故P'(A)>0。在任何λ>0下：

```text
d[L₉(A)+λP(A)]/dA |_(A=A₀) = λP'(A₀) > 0
```

足够小地减小A，会以一阶幅度降低新增prior，原九项则只以二阶上升。原正确目标不再是该增广目标的驻点。

原有序帧对SO(3) RMS在此族中精确为：

```text
A_rot(A)=A sqrt[(N+1)/(6(N−1))]
```

所以该方向确实缩小合法运动幅度，**角acc/jerk仍为零，原九项匹配却变差**。这是“新loss下降/自身jerk低”不能替代联合质量的一个机制例；不说明实际模型就走了这个方向，也不预测真实数据的偏移份额。若gate适应、raw表示或量化改变了目标，本例的实际实现前提也必须另查。[完整九项目标偏置证书](../../logs/c010_rot6d_physical_nullspace_JSON_20261109_v1/full_nine_target_bias_certificate.json)。

## 准入、原生收益与所有边界

一个可证伪解析控制已经足够区分物理解释：对同一合法恒角增量序列，原相邻Log角acc应为零，有效rot6d绝对D²应为正；两者的残差对象本来不同。把prior换为“预测与GT的角运动误差”同时改变目标、坐标、可见信息和梯度；当前原九项已有相应监督项，不自动构成新修法。

本轮决定 **NOT_ADMITTED_DIRECT_ROT6D_INERTIAL_TRANSFER**。它拒绝直接等同为物理恒角速度先验和目标保持的保证，不否定经验正则可能有用。DuoGesture原生DeLeva的FGD/relative LDLJ收益、uniform的退化均沿用[v59](2026-11-09-c010-results-discussion-draft-v59.md)，没有重新计算或隐藏。当前完整姿态、局部/整段幅度、表情、协调、手部和全部成本门不变。[解析控制与准入](../../logs/c010_rot6d_physical_nullspace_JSON_20261109_v1/falsifiable_controls_and_admission.json)。

排重还确认：当前body-log后直接分量差分、非世界/FK或协变jerk的边界早已在[共同父轴敏感性研究](2026-10-27-c010-joint-frame-sensitivity.md)及后续记录中说明。本轮不把它当新发现、不重测旧16例或重开运输指标。

本轮减少了三个未知：有效rot6d正则的精确零集、恒角速度的非零惩罚/轴比例、以及其在完整监督目标正确时仍可能产生的缩幅方向。实际raw decoder的物理对应性、当前主要根因及可合格修法仍未知。

## 唯一下一单元

审查剩下的另一种实现语义：**若decoder输出未经投影的raw6d，同一物理旋转轨迹的不同非退化raw lift是否给出相同二阶差分loss？零raw残差又是否足以限制物理角加速度？** 仅沿本轮已核验的Gram–Schmidt定义做精确符号构造，保持native实际投影/量化位置UNKNOWN，不重复403访问，不准备替代loss或模型。[冻结单元](../../logs/c010_rot6d_physical_nullspace_JSON_20261109_v1/next_single_unit.json)。

I/AT各755更新、v5三比较1115/1039/1268回退、六比较17340成本/30核心及全部STOP保留；H_P_DEFICIT_ONLY=false。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags及IO11/observer UNKNOWN、32MiB/原连续180s NOT_CERTIFIED、helper创建身份NOT_RECORDED；v41/v45准备STOP及退役helper不变。研究与远端传输0，本地文字分析墙钟单列，旧余额不成新预算。[证据与发布入口](../../logs/c010_rot6d_physical_nullspace_JSON_20261109_v1/final_state.json)。
