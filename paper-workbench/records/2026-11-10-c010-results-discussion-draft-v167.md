# C-010 结果与讨论 v167

2026-11-10；承接[v166](2026-11-10-c010-results-discussion-draft-v166.md)。一次窄单元已完成，结论仍为 **UNKNOWN**。本轮减少的是一个关键实际梯度耦合的不确定性，没有取得新动作质量证据，也没有把UNKNOWN当作停止研究的理由。

## 一个实际耦合与预先资格的充分窗口

固定v166的59行非负权重、29项原成本、原分辨guard、quarter变化域及GcapL1，先在模型导入前核验全16个signed列的L1负残差补偿。七个未测实际第八列互积中，只有warm左腕all34 pair_RMS与h=warm左腕free14 pair_RMS的互积影响这份固定证书，其lower权重.0002751263654584997、upper为0。其它六项仅在此份证书中权重为0，不能从原始可行性约束删除。

原固定证书Float上界3.8997379833177903和整个Decimal结果精确复核后，一次符号窗口提议得到充分关闭区间 **[-6364.335896025595, -3952.701267808182]**。整个区间的全59行弱对偶资格上界Float .9995301739407639、80位有向Decimal .99953017394058435819412335759575203709160615683622955941065894629446931066746439，均低于1。窗口包含固定余量，不是必要阈值，不是实测值或缺失数据中点插补。

只做2次G VJP：先h范数和一个CPU梯度bank，再目标范数/能量/None及互积流式归约，分别即时落盘。实际互积 **+3425.3428569692774**，padding .000034253528569692774，保守原始区间 **[3425.3428227157483, 3425.3428912228064]**。旧Schur/fullnorm界[-6364.338307665047,10964.063501223647]包含实测；目标norm102.52808489404454、energy10512.008192040403、h norm110.92143031323063，旧norm/energy/None和12项profile元数据、分支、基点及正则性控制精确匹配。

实测值为正，不在充分负区间内。这不排除其它权重下的关闭证明，也不证明八基域可行。只替换29×8中目标第9行、第7列（零起始）的一个响应区间；其它231项Float与Decimal区间、包含此前96个新互积形成的响应，精确保持。当前新范围剩余六个实际互积未知，历史七未知记录不回填。

## 全部29项更新后的结果

同一份固定证书全59行、16signed列重新补偿：Float上界 **2.4340142261725046**，Decimal **2.4340142261723070590418042586556734048364093405085375278810487100910844655360663**，均未低于1。RHS仍[.536945066466171,.5369450664661725]，Float负列补偿1.9259770077431586。上界变紧只表示信息界改进，不是动作质量或优化最优值改善。

按冻结分支，仅再做一次59约束、17变量的完整29保守原始提议，145个pivot。全部29项quarter上界通过，最大比例 .999998999999997；L1 .002689935366056661低于原cap .00268994828650333。最小分辨比例下界 **.565943162462875**，但下列七项分辨下界仍未通过：

- basis/amplitude；basis/warm_pose41；no_prefix/RightHand/all34/pair_max。
- GT20_std002/LeftHand/all34/pair_max；GT20_std002/LeftHand/free_internal/pair_max。
- GT20_std002/world/RightHand/free_internal/derivative2；no_prefix/pose/25。

完整29行Float/80位有向Decimal逐行核验，不使用中点，不以solver的optimal状态作为不可行证据。因此本次固定弱对偶与单次原始提议均不足，H=UNKNOWN。不能把新旧提议的不同系数或失败行变化解释为收益。标量证明坐标已存储，但未构造参数方向或参数候选。

## 因果解释与边界

本轮排除了“关键未知互积可能恰在该固定证书的已资格充分窗口内”这一信息缺口；实际测量否定这一具体窗口条件。它没有解决完整29原成本的受限八基局部可行性。29项共同可分辨下降策略比全306逐项非增加保护更强，局部域结论不能推广到全G空间、有限步安全或生成质量。

[v165](2026-11-10-c010-results-discussion-draft-v165.md)中14项遗漏一阶退化及warm左free加速度向量残差“负一阶、正有限变化”的反转继续成立。即使未来获得29项局部见证，也须另证FP32/有限步完整代价；不能用一阶符号绕过该反例。[v163](2026-11-10-c010-results-discussion-draft-v163.md)固定八基候选的166改善/15明确退化/3非零未分辨/122不变与16逐值增加、旧六基负结果、I/AT负结果和讨论v5、所有旧STOP/claim/SHA及未知均保留。自然度、协调及原neural最终RNG/flags没有新证据。

## 执行、全部代价与退出

新独立90秒whole/60秒worker/30秒读回合同；旧三小时与前轮余额未借用。只在固定校验192.168.50.158、WIN-V3J7UIJ7742执行，原主机fingerprint、CPU4/RSS16GiB/CUDA allocated10/reserved11GiB/input8GiB/output累计4MiB/单件1MiB/family32GiB和启动GPU10/RAM16/disk48GiB门保持。本机只做源码、元数据与发布协调。

实际whole含退出读回 **13.328秒**，worker completion **10.281秒**（result科学切点9.828秒，两个口径不混用）；准备连接/传输/源输入SHA及资源元数据 **3.844秒**。本地从触发到静态切点协调 **433.359836秒**；切点后至实际调用及发布间隙未完整计时，不能记零。

模型1/权重1/feature包1（4数组）/label包1（7数组），2个新随机tensor；2根native前向/2次完整九项loss、2次G反向/新dot1/即时journal2、SciPy FK4/Torch FK4。固定29证书评估4（含旧控制1/充分窗口资格1），一次LP145pivot、29行postcheck、231项精确控制。0全参数反向/新物理AD或FD/96矩阵重跑/新基/参数向量/干预/恢复写入/有限候选前向/optimizer/更新/原Q。原始legacy fixed_dual_updates=0为未使用通用计数；使用专用fixed29_certificate_evaluations=4，不改写原计数。

峰值RSS2,774,495,232 bytes，CUDA allocated1,105,016,320/reserved1,126,170,624；input hash3,776,015,042 bytes；worker观测family18,844,669,627 bytes；worker科学切点输出计数243,020 bytes，含最终completion等全部读回文件245,487 bytes。参数、buffer和gradflags未变，当前Python/NumPy/CPU/CUDA RNG、flags/platform cache恢复；模型前后SHA均47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5。worker/launcher原生双exit0、无强停、独立noalive及输出SHA收束。当前恢复证据不回填旧neural未知。

## 唯一下一步

`UPDATED_COMPLETE29_FINALBASIS_WEAKDUAL_JSON_UNIT_OR_CLOSE`：只用本次已缓存更新29×8盒响应和单次145pivot最终59基，固定基一次Decimal Gaussian提出非负归一化权重，核验全59行16signed列L1补偿的Float/80位有向Decimal弱对偶。双上界<1才关闭这一固定八基/29原guard/quarter/GcapL1局部域；否则UNKNOWN并记录剩余六实际未知耦合对这一份新证书的非零依赖。无LP重跑、basis交换或权重搜索，不增加模型/AD/数组/候选/有限评估。完整独立新时间、资源、停止、退出合同冻结后才执行；当前无新预算、活跃worker或准备队列，不授权训练或默认推理变更。

证据：[原始结果](../../logs/c010_critical_RMS29_CPU_20261110_v1/readback/result.json)、[模型前敏感性](../../logs/c010_critical_RMS29_CPU_20261110_v1/readback/fixed29_sensitivity_before_model.json)、[互积即时记录](../../logs/c010_critical_RMS29_CPU_20261110_v1/readback/critical_RMS_coupling.json)、[冻结合同](../../logs/c010_critical_RMS29_CPU_20261110_v1/complete_contract_receipt.json)、[完成与边界入口](../../logs/c010_critical_RMS29_complete_JSON_20261110_v1/final_state.json)。本地发布核验仅审查元数据/SHA、范围和历史继承，不能冒充独立科学重算。
