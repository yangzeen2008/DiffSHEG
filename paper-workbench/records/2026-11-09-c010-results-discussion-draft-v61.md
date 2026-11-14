# C-010 结果与讨论 v61：raw6d二阶差分不能唯一代表投影后的物理运动

2026-11-09，完成[v60](2026-11-09-c010-results-discussion-draft-v60.md)冻结的raw6d分支审查。**H_RAW_PHYSICAL_FUNCTION=false；H_ZERO_RAW_IMPLIES_ZERO_PHYSICAL_ACC=false。** 在远离退化的标准Gram–Schmidt定义域中，同一静止旋转可有不同raw二阶差分loss；raw二阶差分为零也可同时具有非零物理角加速度及原口径jerk。

这是人工符号分析，没有研究数组、模型/权重、GT、数值toy、梯度运行、训练、生成、评分、远端或新预算。它闭合的是外部prior的直接物理解释边界，不是当前FM根因或动作质量负结果。

## 既有来源和定义

只重读并重哈希上轮已取得的[标准6D作者源码](https://github.com/papagina/RotationContinuity/blob/9d08729e2d3e3a0b6b04dcac902ab2fd46f32aba/shapenet/code/tools.py#L82)：固定提交9d08729e2d3e3a0b6b04dcac902ab2fd46f32aba，shapenet/code/tools.py:82–95，SHA-256为af2e22d7664b5735649b917680c9d6314ba5bc3119dc7acdac235c9d5806bbde。没有执行源码或重新下载。[上轮字节证书](../../logs/c010_rot6d_physical_nullspace_JSON_20261109_v1/exact_source_byte_manifest.json)。

将raw六维写成两个3向量(a,b)，非退化投影为：

```text
x = a/||a||
z = (x×b)/||x×b||
y = z×x
Q(a,b) = [x,y,z]
```

以下构造均有||a||≥1、||x×b||=1，无零向量、近共线或小值clamp效应。实际DuoGesture是否在计算IBP前投影、量化、标准化，仍UNKNOWN；不重试匿名镜像403，不拿此标准定义冒称native实际实现。[投影范围与排重](../../logs/c010_raw6d_gauge_JSON_20261109_v1/projection_and_dedup.json)。

## 同一物理轨迹，raw loss不同

对一个正交旋转标架(x,y,z)，下面一族raw lift都投影到同一个R=[x,y,z]：

```text
a(s) = λ(s)x(s)
b(s) = μ(s)y(s) + ν(s)x(s)
λ(s)>0，μ(s)>0，ν(s)任意
```

归一化消去λ，叉积消去沿x的ν及正μ的尺度。因此物理轨迹固定，并没有固定唯一的raw轨迹。

一个完全非退化的静止例足以否定物理量唯一性。s∈[0,1]时，比较：

```text
lift 1：a=e₁，b=e₂
lift 2：a=(1+s²)e₁，b=e₂
```

两者每时刻都投影到I。均匀步长h下，第二种raw lift有D²a=2h²e₁、D²b=0，平方残差4h⁴>0；第一种残差为0。固定相同正joint/gate权时差异保留。所有物理姿态、角速度、角加速度及jerk却完全相同。

另对任一已有非零raw残差的轨迹，将两个raw向量同时乘常数2，投影不变，平方残差乘4；无需变时钟、变物理姿态或靠近零。

所以不存在只依赖投影旋转序列的函数F(R₀,…,Rₙ)，能对上述全部合法lift等于该raw loss。它仍可作为**固定decoder表示上的正则**，但这需要明确表示/值域，不能直接说它是lift无关的物理运动量。[不变性反证](../../logs/c010_raw6d_gauge_JSON_20261109_v1/gauge_noninvariance_certificate.json)。

## 零raw残差仍可有非零角加速度和jerk

现在取s∈[0,3]，物理时间t=sΔ，Δ>0，令：

```text
a(s)=(1,s,0)，b(s)=e₃
```

raw六维为仿射函数，任何均匀离散模板的D²raw都严格为0。但投影得到：

```text
x=(1,s,0)/sqrt(1+s²)
y=e₃
z=(s,−1,0)/sqrt(1+s²)

R(s)=R_z(arctan s) R(0)
```

相对总转角小于π/2，且R(0)ᵀe₃=e₂，所以所有相邻principal body log沿固定e₂，无主支或移动坐标比较的干扰。θ(t)=arctan(t/Δ)给出：

```text
ω(t) = e₂ / [Δ(1+s²)]
角加速度 = −2s e₂ / [Δ²(1+s²)²]
```

s>0时角加速度非零，虽然raw二阶差分恒为零。

对四个等间隔符号帧s=0,1,2,3，连续三个角增量恰为π/4、arctan(1/3)、arctan(1/7)。原body-log后分量差分的角加速度模板0:2为：

```text
[arctan(2)−π/2] e₂ / Δ² < 0
```

再一次差分，原jerk模板0:3为：

```text
[arctan(4/3)−arctan(3/4)] e₂ / Δ³ > 0
```

这是用反正切加法恒等式直接得到的严格不等式，没有创建四帧数组或运行计算器。投影良好且raw残差为零，仍不能认证物理角加速度或原jerk为零。[零raw反例](../../logs/c010_raw6d_gauge_JSON_20261109_v1/zero_raw_nonzero_physical_certificate.json)。

## 两种实现语义的合并判决

| 残差对象 | 已明确的解析边界 |
|---|---|
| 有效单位rot6d列向量的绝对D² | v60：完整正支撑的零集只有静止；合法恒角速度受罚，并存在新增prior推动缩幅的条件例。 |
| 投影前非约束raw6d的绝对D² | 本轮：对同一物理轨迹不具有lift不变性；零raw残差不保证零物理角加速度/jerk。 |

二者都不提供“直接等同物理恒角速度先验”的普遍保证。**实际native路径是哪一种、是否有特殊受限值域或其它规范，仍须实现证据，不能从这张表倒推官方模型出了问题。** 也不将归一化raw、移动投影位置或换角损失自动当成免费修法：前者会进入v60已经分析的有效表示语义，后者改变目标、梯度与代价。

DuoGesture的native DeLeva完整包收益和uniform回退沿用[v59](2026-11-09-c010-results-discussion-draft-v59.md)，没有重新读取输出、计算指标或撤销其报告。经验正则不必等于唯一物理量才可能有用；但这里没有新增当前联合品质直接证据，**NOT_ADMITTED_DIRECT_IBP_PHYSICAL_TRANSFER**保持，本分支不再排raw规范化、投影、loss替代或训练准备。

当前冻结配置rot_6d=false，原九项按反归一化AA和旋转Log监督。因此外部raw6d病理本身**不是当前FM抖动/幅度失配实际根因的证据**。原九项、pose、局部/整段幅度、E、协调、手部及全部成本门都不变；当前body/世界/运输的已知边界也不重开。[合并准入与成本](../../logs/c010_raw6d_gauge_JSON_20261109_v1/combined_admission_and_cost.json)。

本轮减少了raw分支的两个实质未知：正则是否在投影等价类上定义唯一物理量（否），零raw残差是否足以限制物理角运动（否）。实际native实现、当前主要根因、自然度与协调仍未由这些反例确定。

## 唯一下一单元

转向此前保留、与输出重定时不同的假说：**保持原物理帧与目标不变，显式语音事件phase坐标能否提供可识别的有限模型条件表示作用？**

只读冻结当前源码/condition manifest，核对raw音频与既有Mel/HuBERT可见范围、事件估计的时间支撑、在线/离线条件和成本。若cue是既有可见C的确定函数，就不能宣称增加Bayes信息；若使用额外raw细节或窗口外音频，就必须计入信息变化。给出匹配容量及事件sham的完整识别设计，或拒绝该具体假说，一次闭包，不开发接口。

这不是重开v58的旧权重post-hoc warp、固定音频格点偏移、窗口曝光phase、平滑或BN路线；普通“多加音频条件”本身也不算新发现。没有启动训练/数组/模型或使用旧余额的授权。[冻结下一单元](../../logs/c010_raw6d_gauge_JSON_20261109_v1/next_single_unit.json)。

I/AT各755更新、v5三比较1115/1039/1268回退、六比较17340成本/30核心及全部STOP保持；H_P_DEFICIT_ONLY=false。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags及IO11/observer UNKNOWN、32MiB/原连续180s NOT_CERTIFIED、helper创建身份NOT_RECORDED；v41/v45准备STOP及退役helper不改。本轮本机分析先于首artifact的一段未计时，明确记NOT_INSTRUMENTED；之后墙钟、研究0和远端传输0分别记录，不冒充完整计时或新预算。[证据与发布入口](../../logs/c010_raw6d_gauge_JSON_20261109_v1/final_state.json)。
