# C-010 结果与讨论 v169

2026-11-10；承接[v168](2026-11-10-c010-results-discussion-draft-v168.md)。本轮以7次G VJP一次测齐剩余六实际耦合，全232个响应现在均有实际测量来源。完整29项弱对偶上界 **0.6011264995365506**（Float）和 **0.60112649953627475430948753390288406018784891384901735196652753425103659230817649**（80位有向Decimal）均严格低于1，**关闭固定八基＋29原成本分辨门＋quarter变化限制＋原GcapL1系数域**。这不是全G或有限动作质量不可行证据；没有训练或默认推理更改。

## 六个实际互积与完整控制

固定h=GT20_std002/LeftHand/free_internal/pair_RMS，一个CPU anchor bank；六target和顺序在模型前冻结。每个目标的norm/energy/actual None与旧coverage精确相等，实际dot有限且在旧Schur/fullnorm Cauchy界内；固定padding=1e−10+1e−8 max(1,|dot|)，先各自即时journal再进行矩阵代数。原始互积如下：

- no_prefix/RightHand/all34/pair_RMS: 2607.751874010502
- no_prefix/RightHand/all34/pair_max: 4600.999553900578
- GT20_std002/RightHand/all34/pair_RMS: 2186.3259270090316
- GT20_std002/RightHand/all34/pair_max: 5658.5461954485445
- GT20_std002/RightHand/free_internal/pair_RMS: 3372.274479555533
- GT20_std002/RightHand/free_internal/pair_max: 5658.5461954485445

warm右all34与free max两个dot相同，符合旧同active-pair局部分支信息；六个标量槽不是六个独立样本或独立机制。全12项profile的值/branch/support、同E9/dev0/t=.25/cold与warm34帧基点、baseline/regularity、G私有262张量/74,978,237坐标、模型SHA、旧8基资格控制保持。

模型前已核验六个旧raw界除同h norm盒精确回到旧响应；新dot padding盒与旧raw界相交后只替换六个第八列。其它226个Float/Decimal区间精确保持，包括先前96互积响应和v167已测warm左RMS。当前29×8=232个响应全部实际来源，当前六个actual未知计数为0；这是新的范围，历史v159九个未发布值/STOP和v167、v168当时未知计数不回填。

## 证书关闭的确切范围

一次59约束17变量原始提议，165pivot；L1=0.0026899455965550432≤原cap 0.00268994828650333，全部quarter上界通过，最大比例0.9999746448636045。最小分辨比例0.5857855267584284，以下七原成本分辨下界未过：

- basis/amplitude
- basis/warm_pose41
- basis/cold_left_pair_RMS
- GT20_std002/LeftHand/all34/pair_max
- GT20_std002/LeftHand/free_internal/pair_max
- GT20_std002/world/RightHand/free_internal/derivative2
- no_prefix/pose/25

各行Float与Decimal的变化区间下界均严格正，因此存在本提议的29项符号共同下降；它不等于通过原guard。完整分辨门未过后，仅对这一提议的固定最终59basis一次Decimal80 Gaussian非负归一化权重提议；无负权重裁剪、无basis交换/LP重跑/权重搜索。再用包含任何盒响应可行坐标的乐观必要松弛，对全部59行、16signed列作L1负残差补偿的Float/独立有向Decimal核验。

Float RHS=[0.6082334354010936, 0.608233435401095]，margin系数=[1.0118324535181424, 1.0118324535181586]，最大负列残差补偿=5.865499745294491e-06。双上界如首段，均<1−1.01e-08。该证书不依赖solver最优或名义线性方程精度，因此是所声明域的关闭证据，而不只是“没找到好系数”。它还排除了“只因为剩余六个耦合界太宽，所以29门未过”的解释：加入全部实际测量，乐观必要域仍无法达到共同分辨倍数1。

不能改写为八基所有方向都冲突：本提议所有29响应符号为正；失败发生在原分辨门、quarter域和系数L1预算联合要求下。29项共同可分辨下降又强于全306逐项非增加保护。已关闭的是这个明确域，不是物理L2范数域、全G、其它策略、有限步可行性或质量结论。

## 因果解释与下一步选择

旧G预算的源代码由v152 `G_private_minus.requested_parameter_displacement_L2` 取得，后续门使用系数L1≤该cap作为足够条件。这种L1域可能比实际单位梯度Gram的L2域小；本轮完整数据与证书使这个差异成为明确可检验的问题，而不是直接加第九个基的理由。

不尝试放大本次固定射线：最小分辨比尚低于.59，而最大quarter比已超过.999，单纯正缩放无法同时补足前者并守住后者。这是原区间记录的诊断，不是新有限实验或允许调剂量。下一步只核验同一份固定质量权重在真实L2域的支持函数上界，不优化新系数或试动作。

[v165](2026-11-10-c010-results-discussion-draft-v165.md)的14项遗漏一阶退化及warm左free加速度向量残差“负一阶、正有限”的反转仍成立；即使未来取得更大局部域见证也不能跳过FP32/有限完整306代价。v163固定八基候选的166改善/15明确退化/3非零未分辨/122不变与16逐值增加、旧六基负结果、原17见证/七基关闭、I/AT负结果/讨论v5和全部旧数据/权重/SHA/STOP/claim/未知均保留。自然度、协调、原neural最终RNG/flags保持未知。

## 实际代价与退出

仅固定192.168.50.158、WIN-V3J7UIJ7742和原fingerprint校验，原CPU4/RSS16GiB/CUDA allocated10/reserved11GiB/input8GiB/output累计4MiB/单件1MiB/family32GiB以及启动GPU10/RAM16/disk48GiB门保持。独立新90秒whole/60秒worker/30秒退出读回，准备180秒单计；旧三小时和前轮余额未借。

实际whole含退出读回 **15.266秒**，worker completion **12.359秒**（result科学切点11.844秒），准备连接/上传/源输入SHA/资源元数据 **4.359秒**，本地触发到静态切点协调 **264.183436秒**；之后调用/发布间隙未全计时，非零。

模型/权重各1，feature包1/4数组、label包1/7数组、新随机tensor2；native基点2根/完整九项loss2、G VJP7（anchor1/target6）、新dot6/即时journal7，SciPy FK4/Torch FK4。完整29原始提议1/165pivot/29postcheck、条件固定最终基对偶1。0全参数反向/新几何AD或FD/旧96矩阵重测/新基/参数向量或候选/临时参数状态/恢复写入/新finite前向/optimizer/更新/原Q。专用remaining_target_reverse_passes=6/new_remaining_dot_entries=6/fixed_basis_dual_proposals=1使用；旧通用critical_*与fixed29_*计数0是未使用字段，不改写原始计数。

input hash 3775948855 bytes；RSS峰值 2772332544；CUDA allocated 1105016320/reserved 1126170624；worker观测family 18845789809 bytes。科学切点输出计数 345152 bytes，完整读回 347739 bytes，口径分开。参数、buffer、gradflags未变，当前Python/NumPy/CPU/CUDA RNG、全局flags/platform cache恢复；模型前后SHA均47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5。原生worker/launcher双exit0、无强停、独立noalive及逐文件SHA收束。当前恢复不回填旧neural未知；本地核验仅元数据/SHA/历史继承，不冒充独立科学重算或动作质量。

## 唯一下一步

`FIXED_V169_CERTIFICATE_TRUE_L2_COMPLETE29_SUPPORT_BOUND_JSON_UNIT_OR_CLOSE`：只用旧合法8基Gram/范数、当前232响应及本次固定58质量权重。先审计cap原L2来源和独立Float/Decimal Gram/正定LDL/逆阵包络，再显式以真实L2域xᵀCx≤1替代系数L1域用于**新的、不同域**证书；旧L1关闭原样保持。令β=Σlower权重，b=Σupper权重，a=Σlower_i·cap·R_i/guard_i−Σupper_i·cap·R_i/(.25f0_i)，全部用区间，必要不等式βm≤b+aᵀx。由支持函数上界sqrt(upper aᵀC⁻¹a)得到m上界，双upper<1−guard才可关闭这一更大物理L2域；否则UNKNOWN，不称L2可行，不许可放宽原29guard或quarter。单次8维区间LDL、8个逆阵基向量三角求解，0LP/权重优化/模型/AD/数组/候选/新finite/训练。完整独立新合同前未发预算，当前无活跃worker/准备队列/余额。

证据：[原始结果](../../logs/c010_remaining6_gate29_CPU_20261110_v1/readback/result.json)、[模型前六耦合资格](../../logs/c010_remaining6_gate29_CPU_20261110_v1/readback/legal_remaining6_before_model.json)、[冻结合同](../../logs/c010_remaining6_gate29_CPU_20261110_v1/complete_contract_receipt.json)、[全部代价](../../logs/c010_remaining6_gate29_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_remaining6_gate29_complete_JSON_20261110_v1/final_state.json)。
