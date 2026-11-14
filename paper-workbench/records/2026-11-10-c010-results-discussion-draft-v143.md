# C-010结果与讨论v143：当前tail分界与旋转分支资格通过

2026-11-10。完成[v142](2026-11-10-c010-results-discussion-draft-v142.md)指定的统一原目标正则性单元。**当前t=.25两给定prefix层的tail第k/k+1项有明确间隔，移动预测的旋转实现分支及模型归一化分母亦通过事前守门。** 因此v142中“单个AD分支可能不是当前原目标局部导数”的具体资格缺口，在当前G私有、固定条件、连续实数延拓范围获得了新证据支持。

这使两目标共同下降的数值几何解释不再仅悬于未检查的top-k平局假设。它仍没有给出实际安全步长、构造或执行方向、完整306项可行性或动作质量改善；字面FP32舍入映射不被宣称为经典可微函数，数值梯度误差界也未升级成形式证明。

## 一次完整取值与原功能不变

[冻结合同](../../logs/c010_objective_regularity_CPU_20261110_v1/plan.json)限定同E9、dev0、quarter原生桥/Y-Z-context-sem、no_prefix与GT20_std002两baseline。仅新增原tail排序分界、Exp/Log实现分支和模型分母的观察量，0AD、0临时参数状态、0参数方向/更新。原函数先照常调用并返回，额外统计在no_grad中读取，不改变排序/公式或正式源码。

两cell的九项、mixed loss、X/clean/Y/Z/context/prefix/sem、所有world标量/向量、47姿态、51物理E及导数，整份baseline packet与v141逐值精确相同；模型whole-state SHA相同。旧306功能及四有限干预只由原合法证据携入，没有再次重跑或把代码成功算成质量证据。

## top-k：需要分开的是选择边界

原tail是八臂链角速度平方残差，按有效导数终点mask选出全部关节×帧，再取最差ceil(0.1*n)项均值。不使用G4另外的时间权重。内部平局只改变同值项的排列，不必使所选集合的和非光滑；关键为第k项与第k+1项是否可分。

| stratum | 有效导数帧 | 关节×帧n | k | kth误差 | 下一项误差 | 边界gap |
|---|---:|---:|---:|---:|---:|---:|
| no_prefix | 33 | 264 | 27 | 0.000554881349671632 | 0.0005518770194612443 | 0.0000030043302103877068 |
| GT20_std002 | 14 | 112 | 12 | 0.0010734143434092402 | 0.0010176458163186908 | 0.00005576852709054947 |

两行事前gap guard均为1.01e-8，均通过；近kth值的条目各1个。原tail未乘250前的scalar分别0.0013558941427618265与0.0024046574253588915，与原九项中的对应项保持精确一致。这里数值是原角速度平方残差空间，不是世界m/s或jerk。

有限个连续误差值在当前点有严格选择间隔，则存在足够小邻域保持同一top-k成员集合；该邻域内tail就是固定项的平滑均值。本轮未将gap除以未知Jacobian来虚构参数半径。33与14的支持身份也明确，不再把两层归约当作同一帧集合。

## 旋转：选中图、阈值和π切点

读取的是原`_gesture_rotation_matrices`及`matrix_to_quaternion`实际调用。target行作为上下文保留，G参数局部资格由moving prediction两行决定，避免把固定target的非光滑性误当参数方向障碍。

| prediction stratum | quaternion候选gap最小 | 标准化real最小 | Log最大角rad | 距π最小rad | 距1e-6小角阈值最小rad |
|---|---:|---:|---:|---:|---:|
| no_prefix | 1.7396340370178223 | 0.9908876419067383 | 0.2702030837535858 | 2.871389627456665 | 0.00029529951279982924 |
| GT20_std002 | 1.7410024404525757 | 0.9912672638893127 | 0.26450639963150024 | 2.8770864009857178 | 0.0002003244444495067 |

候选gap守门约3e-8（无量纲）；Log角距离守门2e-8rad，real守门1e-8，均清楚分开。选中q_abs最小分别1.9817752838134766、1.9825345277786255，远高于原分母floor0.1。唯一选中的候选远离该floor；未被选中的零sqrt候选不应单独被用来否决输出的局部正则性。

Exp的prediction输入距原1e-6阈值最小分别0.003432814497500658与0.003526497632265091rad，守门约3.17e-8/3.14e-8；四元数平方范数最小约0.9999997，分母为正。两prediction的Exp/Log都没有exact-zero条目，本次无需用零范数组合的解析极限挽救资格；该源代码极限说明仍保留。不是只检查几何意义上“远离π”而遗漏实现的候选选择与小角公式切换。

## 模型与目标的局部解释

实际扫描67个LayerNorm、2个BatchNorm1d，eps与eval分母均为正；实际WeightNorm pre-hook为0，不把不存在的hook当成正范数观测。其余当前路径由Linear/SiLU/GELU/softmax和固定mask等组成，eval无随机Dropout，原两次forward的RNG不变控制通过。E、音频与prefix对G私有参数固定，不能将这个资格结论扩写为缺失E→G detach链的全参数梯度证明。

sem Smooth L1在阈值处为C1，固定mask/支持分母与归约不随G参数自行改变。结合本次tail严格分界、旋转活动分支与模型分母，原G私有mixed九项目标在当前局部连续分支有可解释的导数路径；v141幅度的唯一maxpair资格由同baseline packet及既有gap保留。故v142的两条数值梯度共同下降证书现在获得了当前源分支正则性支持。

仍须区分三层：源连续延拓的局部微分关系、已存FP32-AD/double norm-dot的声明数值容差、真实有限FP32参数步。v142余弦约−0.03282525、共同线性斜率约−0.6954等数值没有重算，也没有变成GPU/FK全链严格反向误差界。支持局部共同下降的可能性不等于已执行步长、所有306功能、自然度或协调通过。

## 旧收益退化及不重开事项

本轮0新质量方向。原t=.25三组有限过幅和一阶过幅均保持，主FM/G4/sem的306功能169/13/2/122、91/21/72/122、102/5/77/122及向量26/4/0、30/0/0、21/0/9（原分类次序）逐字节来源保持；G总8退化、28向量改善/2退化，122个E功能不变均不作改善宣称。旧t=.5结论及跨t边界不改。

自然度、协调、感知表情、完整生成/部署代价未知；I/AT各755、v5/六比较REGRESSION_STOP、17340代价/30核心、H_P_DEFICIT_ONLY=false、旧低t/投影/rollout失败均保持。这里解决的是新当前点的正则性资格，不是推翻E299负结果或重开配方；无权重、默认推理或Git提交推送变更。

## 所有成本与退出

新独立180秒任务含退出SHA读回12.078秒；worker9.093秒<150，native监督9.9614396秒。1模型/1checkpoint、2原生根前向（shared/E/G各2）/2九项、4原FK/30向量元组；2tail边界、4Exp、4Log、1模型分母审查；0AD/临时参数状态/参数恢复写入/方向/optimizer/永久更新/RK4/Q/额外预热。fixed Z/context两个原始随机张量仍明确计数。

原CPU4/RSS16GiB/CUDA allocated10-reserved11GiB/input8GiB/output总4MiB/单1MiB/family32GiB及启动freeGPU10/RAM16/disk48GiB保持。峰RSS2159464448B、CUDA allocated741549568/reserved765460480B，输入SHA3772841609B，最终输出74215B；worker/外部named family峰18828735962/18828209418B为不同采样不相加。协调264.555702秒、连接/传输/源SHA与资源准备4.234秒分别记账，发布核验未完整计时，不挪用旧余额。

[状态回执](../../logs/c010_objective_regularity_CPU_20261110_v1/readback/state_restoration.json)认证无参数干预、全部552参数/156042224坐标及buffers/requires_grad/.grad保持，whole-state SHA前后47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5；本次Python/NumPy/CPU/CUDA RNG、flags/platform恢复通过。[独立退出SHA](../../logs/c010_objective_regularity_CPU_20261110_v1/independent_exit_SHA.json)两native0，无活跃worker/强制终止。2827条继承绑定与所有旧数据、权重、SHA、STOP、claim和未知计数保留；旧neural最终RNG/flags、v124/126缺失终态不追认。[收束入口](../../logs/c010_objective_regularity_complete_JSON_20261110_v1/final_state.json)单列已解当前资格与仍未知有限质量。

唯一下一步`ONE_CURRENT_COMMON_TANGENT_WORLD_JERK_COMPATIBILITY_UNIT_OR_CLOSE`：检验v142符号loss+幅度共同线性方向是否同时损害当前cold左腕world jerk向量残差。只能从合法已有值先筛；若缺内积，纳入同一完整有界单元，重建同点g/h作原norm-dot parity控制，新增jerk参数VJP与h_jerk·g、h_jerk·h，求符号方向导数，不构造或执行参数方向、不训练/重开旧投影。复用已验证canonical FK，新增jerk几何导数用固定双档FD验证；计划2原生前向/2九项、3模型相关AD+1几何AD、8原SciPyFK/6TorchFK、0参数状态，并保留两baseline全部评分及原306代价。全部新增调用/数组/缓存/预热/原资源/独立时间与STOP恢复退出SHA先完整冻结，合法才一次否则明确关闭，不拆准备链或扫t/半径。下一预算尚未激活，姿态/表情/协调等全代价可行性仍未决。
