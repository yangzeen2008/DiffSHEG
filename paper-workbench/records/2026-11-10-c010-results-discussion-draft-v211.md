# C-010 结果与讨论 v211

2026-11-10；承接[v210](2026-11-10-c010-results-discussion-draft-v210.md)。**P的物理primary优于N，在cold和warm内各自都成立；但五个warmRight目标均劣于N。排序错配不是仅由.2/.8混合造成，46项幅度读数也没有N/P跨GT目标侧的现象。** 本轮是既有合法JSON的全代价成对证书，0新模型/动作观测，v210固定探针继续关闭。

## 冻结问题与证据资格

`EXISTING_V210_PAIRED_OBJECTIVE_TO_WORLD_RANK_REVERSAL_AND_PREFIX_STRATIFICATION_CERTIFICATE`。N/P/O分别是v210原归一化primary下降、物理等权primary下降、P反向控制。相同实际半径/原E与共享参数/源身份和完整原9项评分的v210资格逐字保留。本轮先固定P−N方向、两strata、全部306/30cos/9ranks/46幅度/12混合检查，不选有利子集，不改checkpoint/输入/参数。

6绑定payload仅v210已合法完成的result+4state packets与原worker**源码**，私有副本SHA精确；只从AST提取原c010_cost_map/c010_costs306/direction，不执行模型入口。成本由每个packet重新映射，完整306值逐项等于原result。E/表情与sem/Y/Z/context/target等身份控制精确。原guard函数1e−5+1e−4|reference|；主表冻结原baseline参考，同时单列N参考的原函数结果，不借阈值中心变化隐藏退化。

每个差值由Float向外nextafter与独立80位定向Decimal核验，包含的是**JSON已保存二进制浮点值的实数差**。不是原神经FP32核误差界、原数值库重算、轨迹或泛化证据。保存FP32混合值与对已保存分层数作精确1/5、4/5实数加权的差单独保留，冻结绝对1e−4核对通过；没有把两种计算误认成逐位相同。

## 前缀分层排除混合伪象

| scope | 评分目标 | N | P | P−N Float向外区间 |
|---|---|---|---|---|
| no_prefix | normalized_primary | 183.7895965576172 | 185.17286682128906 | [1.3832702636718748, 1.3832702636718752] |
| GT20_std002 | normalized_primary | 212.5395965576172 | 215.3386993408203 | [2.7991027832031246, 2.7991027832031254] |
| mixed_reported_FP32 | normalized_primary | 206.7895965576172 | 209.3055419921875 | [2.515945434570312, 2.515945434570313] |
| no_prefix | physical_primary | 113.27371978759766 | 110.67842864990234 | [-2.595291137695313, -2.595291137695312] |
| GT20_std002 | physical_primary | 121.47200775146484 | 118.48695373535156 | [-2.9850540161132817, -2.985054016113281] |
| mixed_reported_FP32 | physical_primary | 119.83235168457031 | 116.92525482177734 | [-2.907096862792969, -2.9070968627929683] |
| no_prefix | full9 | 190.34759521484375 | 191.76036071777344 | [1.4127655029296873, 1.4127655029296877] |
| GT20_std002 | full9 | 220.1554718017578 | 223.00535583496094 | [2.8498840332031246, 2.8498840332031254] |
| mixed_reported_FP32 | full9 | 214.1938934326172 | 216.75634765625 | [2.562454223632812, 2.562454223632813] |

P在物理primary的优势cold为2.5952911376953125、warm为2.98505401611328125；N在原normalized primary和原full9内分别都更低。**正权重混合并非产生此方向相反排序的唯一原因，分层数据已存在错配。** 这不表示P在所有world目标都差，也不是两个目标全局冲突或因果主因识别。

五个warmRight的P−N都超过原baseline guard，而两臂各自相对原baseline仍改善（原v210证据，不重新评分为联合质量）。pair单位cm；D2为运动幅度绝对误差m/s²，与vector残差RMS分开。

| 目标 | N | P | P−N Float向外区间 |
|---|---|---|---|
| GT20_std002/world/RightHand/all34/pair_RMS | 2.434751640432145 | 2.475179761892605 | [0.040428121460459814, 0.04042812146045983] |
| GT20_std002/world/RightHand/all34/pair_max | 3.564874748102966 | 3.6163627577327553 | [0.05148800962978938, 0.051488009629789395] |
| GT20_std002/world/RightHand/free_internal/derivative2 | 1.7071877271737832 | 1.7087412121670602 | [0.0015534849932770098, 0.0015534849932770103] |
| GT20_std002/world/RightHand/free_internal/pair_RMS | 2.3673118565603612 | 2.4019828344614336 | [0.03467097790107231, 0.034670977901072327] |
| GT20_std002/world/RightHand/free_internal/pair_max | 3.1756166185908725 | 3.227104628220662 | [0.05148800962978938, 0.051488009629789395] |

四个pair幅度N/P均低于GT，N更接近GT；warmRight freeD2两者均高于GT，N更接近GT。全部46world幅度行的N/P目标侧一致，**无跨GT后绝对值反转**；不是声称原误差不含绝对值或所有baseline/O都不过零。raw、GT、单位、误差及侧别完整保存。

## 全部收益与退化

P相对N的306代价，按原baseline guard：**39DOWN、141UP、4非零UNRES、122EXACT**；raw为40降、144升。30cos为**5升、25降、0exact、0unknown**，不把cos当自然度/协调，重叠窗口也非独立样本。P仍有39项明确优势，不能宣称N全局支配P；N/P各自原baseline退化继续以v210数字保留，不能用本轮成对排序改写历史质量。

四UNRES为coldpose0/25与cold左手all34/free_internal D1向量残差；完整所有DOWN/UP/raw/阈值/N参考判定在[306证书](../../logs/c010_paired_rank_JSON_CPU_20261110_v1/readback/paired306.json)。122EXACT为held E成本。所有30方向值/样本数/正反控制同样保留在[方向证书](../../logs/c010_paired_rank_JSON_CPU_20261110_v1/readback/paired30cos.json)。

本轮减少了两个替代解释的不确定性：**分层混合伪象不是唯一解释，N/P幅度越过GT也不能解释该错配。** 尚不能在world几何、跨关节、幅度/方向项与历史训练之间任选一个作为根因；下一步先对现有world向量MSE做完整代数分解，而不是重试候选。

## 全部成本与退出

仅固定.158/原账户/SSH指纹，初始probe无研究Python。4源审查、19源码变异/6依赖删除/8gate负fixture先过；审查工具第一次只替换一个重复token导致一条删除fixture没删除所有出现位置，激活前修成全出现位置替换后19项均拒绝；没有worker重跑或改科学阈值。

新30whole15worker15exitsoft12forecast8、CPU1/RSS256MiB/input2MiB/output2MiB单1MiB/family32GiB/freeRAM16disk48GiB/prep180分计。实际whole **3.375秒**、worker **0.985秒**、退出回读 **1.266秒**；准备传输 **2.969秒**、初始pin/probe **1.781秒**另列。本机工程协调发布未全计时非零；不沿用旧3小时余额，无下一预算。

306成对成本、30cos、9目标排序、46幅度行、12FP32/实数混合检查，双精度区间，0NumPy/Torch/model/checkpoint/数组/AD/FK/FD/solver/参数候选/新端点/ODE/训练更新。输入哈希534565bytes；completion前输出384463、全部12输出385579bytes。RSS峰/最终均30109696/30109696bytes；worker/external family峰18847151624/18846580481bytes分列，两次family检查。

PythonRNG未变、无数值库、末次资源通过、worker/launcher原生双0、无force/noalive/12输出SHA回读。0模型意味着没有本轮神经状态可补回原neural/v194/v188未知。6327继承绑定与旧数据权重SHA/STOP/claim和未知计数不变；默认推理未改，无Git提交推送或其它服务器操作。自然度、协调、历史主因仍未知，CPU通路成功不算动作质量。

## 唯一下一步

`EXISTING_V210_ALL30_VECTOR_MSE_AMPLITUDE_DIRECTION_RESIDUAL_DECOMPOSITION_CERTIFICATE`：只用现有4states×30world-vector tuples，定义a=预测RMS、b=GT RMS、c=cross mean dot，幅度项A=(a−b)²、方向项D=2ab−2c，保留ε=savedMSE−(a²+b²−2c)及原identity_roundoff_guard。双向外Float/80Decimal证书核对全30个P−N的∆savedMSE=∆A+∆D+∆ε，判定P更差的向量行是否均由方向项增加主导，任何反例/混合/未分辨原样保留；不预设25cos下降就解释一切。

必须保存全部120tuples、30pair、原306/cos/正反控制/单位/原guard；D非负要实际认证，不能把容差Cauchy当精确正性。只解释保存readout的代数贡献，不当神经内生机制、历史原因或训练目标准入。0模型/数组/AD/FK/FD/solver/候选/ODE/训练；4审查与完整闭包/代数符号余项负fixture后一次新CPU30whole15worker15exitsoft12forecast8/CPU1RSS256MiBinput2output2单1MiB/family32/freeRAM16disk48/prep180分计，失败STOP不重试。**本轮不启动、不发下一预算；旧固定提议继续关闭。**

证据：[完整结果](../../logs/c010_paired_rank_JSON_CPU_20261110_v1/readback/result.json)、[分层与幅度](../../logs/c010_paired_rank_JSON_CPU_20261110_v1/readback/rankings_and_amplitudes.json)、[全成本](../../logs/c010_paired_rank_JSON_complete_20261110_v1/all_cost_time_and_calls.json)、[下一单元](../../logs/c010_paired_rank_JSON_complete_20261110_v1/next_single_unit.json)、[完成入口](../../logs/c010_paired_rank_JSON_complete_20261110_v1/final_state.json)。
