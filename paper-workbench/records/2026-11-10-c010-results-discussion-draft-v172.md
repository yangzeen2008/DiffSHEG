# C-010 结果与讨论 v172

2026-11-10；承接[v171](2026-11-10-c010-results-discussion-draft-v171.md)。一次固定九维KKT权重提议后，完整29项的**全球有符号坐标**真实L2弱对偶双上界为 **0.8567562939316935**（Float）与 **0.85675629393159863642581761933299096762586025999255972250401445861291490701322643**（80位有向Decimal），均严格<1−1.01e-08。因此，**固定八基＋29原成本分辨门＋quarter变化域＋原请求参数L2预算**的局部域关闭。此结论不依赖solver最优或KKT精度，不外推到全G、其它参数块、有限动作质量或训练永久禁令。

## 权重只由固定轨迹提议

只读v171缓存提议/恢复状态、v169实际232响应、v170已资格8基Gram逆阵。固定七个原分辨失败lower行和唯一quarter最紧upper行；原58行提议矩阵、row scale、名义Gram、raw有符号坐标及固定headroom身份精确控制。沿raw坐标符号的端点导数只用于**提议**八个质量权重与norm乘子λ：八个stationarity方程＋Σlower权重=1，合成一次九维Decimal80带部分主元Gaussian。没有SLSQP、原始优化器重跑、换支持集或搜索权重。

本次9个主元可分辨，名义KKT最大残差1.6292E-78；λ=0.33901618594993847960420139639531349406704384240466838441490097800866430083164299。两者仅为过程记录，不是证明。八个质量权重无负值裁剪，max归一化后即时journal，再嵌入完整58质量行；其它权重为0仍保留对应原始约束，不意味着它们无关。非零归一化权重如下：

- lower/basis/amplitude: 0.0011545530153399023
- lower/basis/warm_pose41: 0.0017204423988444065
- lower/basis/cold_left_pair_RMS: 0.0003846561238613566
- lower/GT20_std002/LeftHand/all34/pair_max: 0.005791291371612714
- lower/GT20_std002/LeftHand/free_internal/pair_max: 0.0006267060529989906
- lower/GT20_std002/world/RightHand/free_internal/derivative2: 0.00019716155108188055
- lower/no_prefix/pose/25: 1.0
- upper/GT20_std002/LeftHand/free_internal/pair_RMS: 0.18048715594825643

权重受各成本单位/guard归一化影响，不能把cold pose25的权重1直接解释为因果重要性或独立样本贡献。

## 全局弱对偶才是证据

新的证明使用全部原响应盒而非提议orthant的端点导数。对任何有符号x=z/cap、xᵀCx≤1及盒内实际响应，原29项必要条件给出βm≤b+aᵀx。其中β=Σlower权重，b=Σupper权重，a=Σlower_i·cap·R_i/guard_i−Σupper_i·cap·R_i/(.25f0_i)。因此βm≤b+sqrt(aᵀC⁻¹a)。这是所有orthant的证书，不只限制提议的符号。

缓存8基逆阵沿用旧资格，不重做分解或逆解；检查128个旧恒等式包络、重构Float/独立Decimal Gram精确匹配，并保留全部64个支持二次型项。Float根用nextafter，Decimal正确舍入sqrt后用next_minus/next_plus向外。

Float β=[1.0098748105137314, 1.0098748105137472]，b=[0.1804871559482559, 0.18048715594825696]，aᵀC⁻¹a区间[0.46885119523637536, 0.4688544115386943]，支持函数区间[0.6847270954448752, 0.6847294440424586]。双上界如首段，闭域guard=1.01e−8；同时核验新上界没有低于既有v171部分margin下界0.8567538209071256，无原始/对偶矛盾。

在此声明域内，原guard单位的共同线性变化倍数具有保守下界 **0.8567538209071256** 与上界 **0.8567562939316935**。这不是85.7%动作质量，不是solver点估计最优，也不是对有限动作评分的区间。上界低于1才说明这些原分辨要求不能同时达到。

## 减少的不确定性与因果范围

v169排除了“只因六个实际耦合仍未知/区间太宽”的解释，但当时仅关闭系数L1域。v170明确L1与原真实L2域不同；v171的一份L2提议虽通过norm和quarter却仍未过七个guard。本轮补上全球弱对偶证据，说明**在固定八基内，失败不能仅归因于L1代理限制**，真实L2预算下也达不到完整29项原分辨门。

不等于所有参数方向冲突：八基是G私有262张量/74,978,237坐标中的受限子空间；全G私有空间及E/shared或其它策略仍未排除。本结论限定同E9/dev0/native t=.25、cold/warm34帧点及原分支/正则性资格，不推广到人群或其它时钟。29项共同可分辨下降也强于全306非增加要求。

没有新动作质量证据。v165 warm左free加速度向量残差负一阶/正有限反转及14项遗漏一阶退化保留；v163固定候选166改善/15明确退化/3非零未分辨/122不变与16逐值增加、旧六基负结果、原17见证/七基闭域、I/AT负结果/讨论v5及所有旧数据/权重/SHA/STOP/claim/未知不改写。自然度、协调和原neural最终RNG/flags仍未知。

## 实际代价与退出

仅已授权192.168.50.158、固定主机/account/fingerprint。独立30秒whole/15秒worker/15秒退出读回，CPU1/RSS256MiB/input4MiB/output总单1MiB比原上限更紧，原family32GiB/freeRAM16GiB/disk48GiB/准备180秒保持；CUDA未初始化、旧预算未借用。

whole含退出读回 **6.704秒**，worker **4.359秒**，准备连接/上传/源输入SHA/资源元数据 **2.578秒**，本地触发至静态切点协调 **287.401096秒**；之后调用/发布间隙未完整计时，非零。KKT9线性系统1/9Gaussian步骤、固定支持8行仅供提议、全58质量行29目标、缓存逆阵128包络/支持64项。0新Gram分解/逆解、0原始/SLSQP/LP重跑、权重搜索或支持变更、0NumPy/SciPy/模型/权重解码/AD/FK/数组/参数方向候选/finite/Q/更新/训练。

input JSON 479360 bytes，RSS峰值 24514560，worker family 18846435207 bytes；科学切点输出 84671 bytes，完整读回 85380 bytes。Python RNG未变、无数值数组库或neural状态载入，原生worker/launcher双exit0、无强停、独立noalive及逐文件SHA通过。旧neural状态未知不回填；本地发布核验只做元数据/SHA/历史继承，不冒充独立科学重算或动作质量。

## 唯一下一步

`FIXED_V172_AGGREGATE_OUTSIDE8_FULL_G_NORM_BOUNDS_JSON_UNIT_OR_CLOSE`：先用现有合法各目标norm/energy、完整232投影响应和资格逆Gram，界定这一固定证书梯度组合H的八基外分量。H=cap·Σ(lower/guard−upper/quarter)·grad_G f；非零支持中四个basis成员的正交残差按定义为0，另四个非basis目标分别计算已知投影能量与单体残差区间，只用三角/反三角界包住加权残差总范数，不假定残差独立或同向、不填中点。与本轮已知投影支持区间经Pythagoras结合，只有全G私有支持函数的Float/Decimal双上界仍<1才可扩展排除到全G私有局部域；否则UNKNOWN并记录尚缺的残差交叉项及本固定证书允许的残差半径。单份证书不能迁移不代表全G可行。此旧JSON发现先于任何第九基或新GPU工作，0模型/AD/新互积/权重搜索/候选/训练；完整新合同前当前无预算、活跃worker或准备队列。

证据：[原始结果](../../logs/c010_KKT9_L2_dual_CPU_20261110_v1/readback/result.json)、[权重即时记录](../../logs/c010_KKT9_L2_dual_CPU_20261110_v1/readback/KKT9_weight_proposal.json)、[冻结合同](../../logs/c010_KKT9_L2_dual_CPU_20261110_v1/complete_contract_receipt.json)、[全部代价](../../logs/c010_KKT9_L2_dual_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_KKT9_L2_dual_complete_JSON_20261110_v1/final_state.json)。
