# C-010 结果与讨论 v220：新T／N目标收益中径向项更大，不能沿用旧对齐主导解释

2026-11-11（本轮触发UTC11-10）。接续[v219](2026-11-10-c010-results-discussion-draft-v219.md)唯一下一步，完成新T−N的30个向量对/60状态元组的双精度区间分解。**cold左手free_internal D2上，径向平方收益约.01367623，大于幅度加权对齐收益约.00852123；对齐收益主导假说false。** 两项都改善，闭合余项约10⁻¹⁵。全30对18满足对齐主导、12不满足、0未分辨；不能把旧R/O对齐主导结论转给这组新数据。

本轮减少了“新T相对N的C收益主要是哪种保存误差成分变化”的不确定性，只是同一读数的代数归因。不是网络/训练历史因果份额、频率或关节贡献、纯角度/相位/语音协调解释，也没有新动作质量。

## 原始定义与资格

每个状态以保存的二进制标量a=prediction_RMS、b=target_RMS、c=cross_mean_dot、m=vector_residual_MSE定义A=(a−b)²、D=2ab−2c、epsilon=m−(a²+b²−2c)。因此精确表达式m=A+D+epsilon。30对的b/样本数/阶数/单位保持，C的RMS与v219全表、30cos逐项精确匹配。

ΔA采用(aT−aN)(aT+aN−2b)，ΔD采用2b(aT−aN)−2(cT−cN)，Δepsilon采用Δm−(aT−aN)(aT+aN)+2(cT−cN)。这三项与Δm是同一组保存二进制输入的精确多项式表达式，1个七变量整数多项式系数恒等式独立核验为零。5个Fraction真值例覆盖D收益、D恶化、径向更大、相等和小二进制差；两lane均包围精确状态与差值并给出正确分类。

Float每步向外nextafter；Decimal每步80位有向运算，符号用copy_negate精确保留。TRUE用D收益下界大于|ΔA|上界，FALSE用D收益上界不大于|ΔA|下界等充分反证，避免把保守上界当成精确值。不同lane自有absupper得到的margin不强迫互相包含；1个角色反例核验两种不同lower证书均可安全。每个状态A非负、epsilon在原identityguard内、Cauchy在原guard内，D不裁负。

原`identity_residual`是原程序舍入后的残差；此处epsilon是按保存二进制输入定义的精确多项式余项，两者不要求逐位相同，原值均保留。它不是独立物理噪声或历史误差来源。[完整资格](../../logs/c010_T_N_vector_split_JSON_CPU_20261110_v1/readback/arithmetic_qualification.json)。

## 目标结果与全部30对

目标为`no_prefix/LeftHand/free_internal/derivative2`，32样本，aN=2.877459112759055、aT=2.874074108635837，b=.8556469468306547 m/s²。两个预测的二阶动态大小都高于目标；T相对N缩小该失配。cos从−.040101958667666304变为−.039594436035163535，仍为负而非已对齐。

| 差项（T−N） | Float向外区间，单位m²/s⁴ |
|---|---|
| ΔA | [−.01367622678316555,−.013676226783165527] |
| ΔD | [−.008521228923691974,−.008521228923691964] |
| Δepsilon | [−1.6666355795447176e−15,−1.636277918715123e−15] |
| ΔMSE | [−.022197455706859163,−.022197455706859156] |

D收益减|ΔA|的安全margin整个为负：Float约[−.005154997859473587,−.005154997859473552]；80Decimal也严格负，故不是区间太宽或未分辨。闭合区间Float跨0、Decimal约[−1e−81,2e−81]，符合精确恒等式。完整独立Decimal各项见[原始结果](../../logs/c010_T_N_vector_split_JSON_CPU_20261110_v1/readback/result.json)。未把A/D分配报告成因果百分比。

全30对的同一局部主导性命题18TRUE/12FALSE/0UNKNOWN，完整60状态A/D/epsilon、30差、原cos/guard及各lane边界见[30对全表](../../logs/c010_T_N_vector_split_JSON_CPU_20261110_v1/readback/vector_component_pairs.json)。不同部位/阶数/单位及冷all34/free重复不可合成独立总体份额；D含幅度乘积，不是纯方向损失。

## 完整代价与解释范围

v219 TvsN仍82DOWN19UP83非零UNRES122EXACT/raw124降60升/cos29升1暖左freeD3降；v218 Tvsbaseline仍174DOWN6UP4非零UNRES122EXACT/raw8UP/cos1右crossingD3降。径向收益不意味着整体少动或幅度全面改善：同组cold左手max跨度误差和其它幅度/姿态成本仍恶化。所有306/30cos、原九项分层、收益退化和实际半径微差保留，不能以本轮分解消掉它们。

旧v212失败P−N的缺失pair及实际失败参数仍UNKNOWN，本轮是新T/N，不是修复重跑；旧N/P/T、v203/v205及其它闭路线不重开。v139/v140已经完成原两时间点/显式t缩放范围研究，不因当前发现另开t=.5重放或低t补偿。v193精度STOP、v204前缀crossing支持界是不同范围，未被本结果回填。

实际30pair/60state/120lane资格、1多项式/5Fraction/1role，0模型数组ADFKFDsolver候选ODE训练。新30whole24worker6exitsoft20forecast8，实际whole3.578秒、worker1.156、退出1.250；准备2.953及初始pin/noactive1.796秒分别计时。本机工程协调发布未全计时且非零，旧余额不复用。

CPU1/RSS256MiB/input2/output2单1MiB、family32GiB/freeRAM16/disk48GiB/prep180保持。输入550,078 B，最终11输出286,612 B，RSS25,767,936 B；worker family18,847,073,370/外部18,846,481,844 B不同采样分记，无CUDA及数值模块。4审查/25源码/9闭包限额/8准入负fixture通过、唯一worker/native双exit0/noalive11SHA、stderr空、PythonRNG未变。[完整账本](../../logs/c010_T_N_vector_split_JSON_complete_20261110_v1/all_cost_time_and_calls.json)、[收束](../../logs/c010_T_N_vector_split_JSON_complete_20261110_v1/final_state.json)。

6866旧绑定、I/AT负结果/v5、STOP/claim/SHA/所有未知计数保持。自然度、协调、原neural最终RNG/flags及历史训练根因未知；默认推理、用户改动、旧数据权重不改，无Git提交推送。

## 唯一下一步：新机制单候选筛选，资格不足就形成关闭证据

`FIXED_TEMPORAL_SPD_PRIMARY_METRIC_CAUSAL_PROBE_OR_COMPATIBILITY_CLOSE`：筛选一个固定的**时间非对角主项度量**，不继续分解同一目标。原FREE suffix n=34或14的整数D2算子B2，Mraw=I+B2ᵀB2/16，再除平均对角d=1+6(n−2)/(16n)；G主项改变，E主项与原八辅助保持。无可调λ/扫描，Z分布/桥/通道方差/默认推理不改。

这一候选尚无收益证据。动机仅是现有主项、总项近乎平行却物理投影不同，以及新C收益并未全面改善跨度；尝试受界的跨时间优化几何，不能称其已解决幅度/抖动。它不同于已关闭v210通道σ²权重P、旧AR噪声、clean SO3 G4删组/重组、桥/低t补偿及投影路线，不重跑旧候选。

必须先在同一完整单元里做源码/精确有理资格：M正定与谱界、n34/n14归一化、原mask/192/1000/E不变、λ0精确回到原N张量。[v214](2026-11-10-c010-results-discussion-draft-v214.md)的正对角隐藏S结论是已知边界，**不能直接推广为非局部masked矩阵**。只允许证明固定且实际已观察的诊断mask条件风险范围；完整训练mask可观察性/总体相容性仍未知，不准入训练。若必要因子分解、观察条件或源闭包无法证明，就在模型前关闭该具体候选并记录反例/未知，不无限拆准备或勉强启动。

若资格通过，在新180秒独立上限内完成原T配对VJP和新S VJP、原半径两新S正负临时状态、6native/6原九项、FK8/Torch8/2恢复、全306/30cos与保存原−T控制比较；H要求完整弱支配且cold左C与max跨度误差同时严格改善，所有raw/可分辨UP和余弦退化保留，失败关闭这个固定M/半径/支持，不外推整个机制家族。完整冻结定义/质量门/代价/STOP/恢复见[下一单元](../../logs/c010_T_N_vector_split_JSON_complete_20261110_v1/next_single_unit.json)，当前尚未分配下一预算或启动，训练仍0。
