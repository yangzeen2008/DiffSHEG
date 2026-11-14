# C-010 结果与讨论 v171

2026-11-10；承接[v170](2026-11-10-c010-results-discussion-draft-v170.md)。一次固定八基、完整29项、原真实L2预算的标量原始提议已完成。**真实L2范数与全部quarter门通过，但七项原成本分辨下界失败，最小比例0.8567538209071256；结论UNKNOWN。** SLSQP的success不作为局部见证、最优或不可行证据；未构造参数方向或有限候选，没有新动作质量。

## 唯一提议和全部29项门

先在固定192.168.50.158读取实际NumPy1.26.4/SciPy1.13.1的metadata、minimize入口、SLSQP wrapper和原生pyd SHA。只读源码确认maxiter/ftol/解析Jacobian/callback接口，不在本机执行数值研究。科学worker内重新核验所有版本与SHA后，一次SLSQP调用：17变量为8个正部分/8个负部分和共同margin，58个完整29项上下界线性约束＋1个原L2二次约束。

全部线性行直接使用实际响应区间的保守端点，不取缺失数据中点。名义Gram只用于提出系数，保持在原资格Gram盒内；正负分量界来自资格逆Gram对角上界，margin范围[0,4]。唯一初值为v169坐标/cap的正负分裂、margin0；固定解析Jacobian、max200、ftol1e−10。返回后只施加预登记的一次.999999余量，不重启、换solver、剪裁返回值或后验归一化修复。

SLSQP状态0（Optimization terminated successfully），6次major迭代、6次函数与6次Jacobian，全部轨迹落盘，报告margin=0.856754677645405。这些是提议过程记录；资格只依赖随后完整29响应及64项Gram范数的Float/独立80位有向Decimal核验。

全部quarter上界通过，最大比例 **0.9999989998335307**，唯一最紧行 **GT20_std002/LeftHand/free_internal/pair_RMS**；以下七项原成本分辨下界仍不过门：

- basis/amplitude
- basis/warm_pose41
- basis/cold_left_pair_RMS
- GT20_std002/LeftHand/all34/pair_max
- GT20_std002/LeftHand/free_internal/pair_max
- GT20_std002/world/RightHand/free_internal/derivative2
- no_prefix/pose/25

每项保留原guard、quarter及同点真实响应盒。不得因为许多其它行下降或solver success而忽略这七项。与之前L1域的不同提议不能比较为动作收益。

## 原L2预算与L1域的区分

原requested L2 cap=.00268994828650333保持。提议在固定余量后的参数L2范数区间为 **[0.0026899455503158086, 0.0026899456427941807]**；Decimal为 **['0.0026899455503158210401470089942398462647277877471718526576044685159369558960372491', '0.0026899456427941696456039234710586348943642903694470525682558765695299368737105199']**。cap比例区间 **[0.9999989828103628, 0.9999990171896009]**，严格通过原范数预算，norm guard=1.01e-08。

系数L1区间 **[0.004278052391176185, 0.004278052391176195]**，Decimal **['0.00427805239117618967169200290545649778550796327181160449981689453125', '0.00427805239117618967169200290545649778550796327181160449981689453125']**，严格大于同数值cap，因此该提议确实位于已关闭的系数L1域之外。它仍未通过29原分辨门；这只具体展示L1代理域与真实L2域的差异，不能推出L2域存在合格见证。v169的L1域上界.601关闭证书不变，v170同固定权重的真实L2上界2.070不足也保留。

所有29物理响应符号仍为正，但原分辨门未过；原真实L2域可行性/不可行性仍未知。下一步可从本次七个下界与一个quarter最紧行提出一份固定KKT权重，但KKT方程和solver状态都只能用于提议，仍须全29全球支持函数弱对偶证明；不允许重跑优化器追逐结果。

## 因果范围、质量与退出

本轮检验了“以原真实L2替换保守L1代理后，一次完整原始提议能否通过29门”。结果否定的是这一份提议的资格，不是否定整个L2域，也不把L1代理认定为唯一根因。未放宽任何原29guard/quarter或实际范数预算，未扩基、改变模型或默认推理。

[v165](2026-11-10-c010-results-discussion-draft-v165.md)的warm左free加速度向量残差负一阶/正有限反转以及14项一阶遗漏继续保留。v163固定候选的166改善/15明确退化/3非零未分辨/122不变、16逐值增加，旧六基负结果、原17见证/七基关闭、I/AT负结果与讨论v5、全部旧数据/权重/SHA/STOP/claim/未知均不改写。自然度、协调与原neural最终RNG/flags保持未知；局部数学通路成功不算动作质量证据。

独立新45秒whole/30秒worker/15秒退出读回；CPU1、RSS512MiB/input4MiB/output总单1MiB比原CPU4/RSS16GiB及原IO上限更紧，原family32GiB/启动freeRAM16GiB/disk48GiB保持，CUDA未使用。准备180秒单计，旧三小时及前轮余额未复用。

实际whole含退出读回 **3.891秒**，worker **1.719秒**，其中优化调用 **0.266秒**；实现源读取准备 **0.922秒**，实际启动连接/上传/源输入SHA/资源检查准备 **2.562秒**。触发至静态切点wall=393.25137秒已包含源准备；扣除此重叠后的本地协调为392.329370秒，不能再把源准备与该wall相加。之后调用/发布间隙未完整计时，非零。

只创建58×17、8×8、17维等系数数值数组；worker旧通用arrays_decoded=0指未解码动作或参数数组，不表示没有小型数值数组。原29项postcheck29、Gram项64、固定余量1、提议1/major迭代6/函数6/Jacobian6，0重启/换solver/后验归一化、0模型/权重解码/AD/FK/动作参数数组/参数方向/候选/finite/Q/训练更新。输入JSON及运行时绑定计数 683385 bytes，RSS峰值 59379712，worker family 18846293034 bytes；科学切点输出 131057 bytes，完整读回 131777 bytes。

Python RNG未变，NumPy库导入后的本进程RNG未变且退出恢复核验通过；未载入neural状态，不能回填旧neural最终恢复未知。worker/launcher原生双exit0、无强停、独立noalive及逐文件SHA完成。本地发布核验仅元数据/SHA/历史继承，不冒充独立科学重算。

## 唯一下一步

`FIXED_V171_KKT9_WEIGHT_PROPOSAL_TRUE_L2_COMPLETE29_WEAKDUAL_JSON_UNIT_OR_CLOSE`：只用当前缓存轨迹，固定上述七个原分辨失败行和唯一quarter最大行作为**名义权重提议**的支持；9未知为七个lower权重、一个upper权重和norm乘子λ。用原raw有符号坐标、其sign端点导数、同名义Gram，八个stationarity方程与Σlower=1构成一次Decimal80九维Gaussian提议；固定去负/max归一化后嵌回全部58质量行，不搜索支持集或重跑SLSQP。KKT残差与乘子不作为证书，最终仍用全部原响应盒及资格Gram逆阵，全球βm≤b+aᵀx、xᵀCx≤1的支持函数Float/独立Decimal双上界<1−guard才关闭真实L2域；否则UNKNOWN。完整独立新合同前无新预算/活跃worker/准备队列；0模型/新基/参数方向候选/finite/训练。

证据：[原始结果](../../logs/c010_trueL2_primal_CPU_20261110_v1/readback/result.json)、[完整提议轨迹](../../logs/c010_trueL2_primal_CPU_20261110_v1/readback/scalar_proposal.json)、[实现源准备](../../logs/c010_trueL2_primal_CPU_20261110_v1/runtime_source_preparation.json)、[冻结合同](../../logs/c010_trueL2_primal_CPU_20261110_v1/complete_contract_receipt.json)、[全部代价](../../logs/c010_trueL2_primal_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_trueL2_primal_complete_JSON_20261110_v1/final_state.json)。
