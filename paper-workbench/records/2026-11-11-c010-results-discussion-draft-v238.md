# C-010 结果与讨论 v238：暖右段内D2的成对退化已含不利一阶分量

2026-11-11，触发UTC2026-11-10T20:04:15.656Z。接续[v237](2026-11-11-c010-results-discussion-draft-v237.md)。**新Cw=暖右free D2向量误差梯度，与“保护−位移减旧Acc−位移”直接点积区间[.010126439915175442,.01012644250380757]>0，Htrue。** 该退化在表示梯度的一阶模型中已存在，不只在有限余项里出现；不是主导比例或联合质量证据。

## 固定因果问题与资格

原E9/t=.25、cold0/warmGT20、输入/clean/target/9原损失精确，完整306保存基点绑定而未重新评分。A/S/W三旧梯度SHA/norm/None精确。只对暖右14自由源帧的D2残差RMS增加新目标（12个D2样本，m/s²）；保留非零预测/目标/残差和原单位顺序。Cw基点5.141698554913601与已存5.1416985549136相符；Torch/SciPy位置、旋转parity≤1.12e−15。

新物理AA链1次AD，固定最大绝对梯度坐标flat3534（frame25/joint3/axis0），AD33.83149759077793，ε=1e−6中央FD33.83149758962034，差1.1576e−9通过预冻结OR门max(1e−6,1e−3|AD|)，没有改ε或坐标。**这只资格一个物理坐标，不是全局AD/网络导数误差界。** 新Cw Gprivate梯度norm608.2381761329192，SHA `feab891e4182945e2e31930aa7809eec0216c0fd0b34041de8281f28d8a6751e`，None[]。

启动前查明旧next的FK2/Torch4遗漏了暖目标预测/target独立parity。为保留原cold S函数AST不变，实际冻结FK4/Torch6（含新FD2）；旧合同及[更正收据](../../logs/c010_warm_right_D2_attribution_CPU_20261111_v1/contract_correction.json)保留，0运行前更正，其余AD/样本/时间资源不变。不是看到结果后的补算。

## 实际位移投影与有限差

旧Acc−与保护−只在CPU虚拟重建为新测量控制：实际deltaSHA、norm、61459431/61480590改动坐标均精确复现，不安装、不做候选前向。三个差阵各74978237坐标全部满足精确FP32源差资格，0Fraction例外。三组dtype角色和一个两坐标精确乘法参考通过；一般64×32点积包含乘法舍入及所有归约的3N操作界。helper历史文案中的W为通用FP32右操作数，本轮实际传入**CW**，由源码和目标绑定核验。

| 量 | Float区间 |
| --- | --- |
| 旧Acc−位移·Cw | [−.27377472036095873,−.2737746851606808] |
| 保护−位移·Cw | [−.26364827897286697,−.26364824412978954] |
| 直接成对位移·Cw | [.010126439915175442,.01012644250380757] |
| 已存成对有限差 | [.010013768650848574,.010013768650848577] |
| 有限差减直接投影 | [−.00011267385295899575,−.00011267126432686415] |

直接pair不是两个已舍入dot点值相减；独立“两dot区间差”与直接pair相交。新投影减少的正是这项未知：**相对旧Acc步，保护配方在共同基点表示梯度模型里已削弱暖右D2下降**。两步自身投影仍负，不可说保护步把Cw相对基点抬高；有限值也都低于原基点。余项混有有限映射、度量、AD/算术等未分摊因素，不称纯曲率或实际因果比例。

## 完整收益、退化和成本

所有旧质量证据保持：保护步相对旧Acc步44DOWN62UP78非零UNRES122EXACT/raw106UP/cos17DOWN，暖Acc及冷左S/跨度误差收益不抵消交换；保护步对原基点30UP39rawUP2cosDOWN。旧I/AT/v5、所有闭路线、STOP/claim、neural最终RNG/flags未知、自然度未测/协调未建立均保留；本轮没有新候选质量。

唯一worker：2native2full9、4Gprivate VJP+1physicalAD=5AD、FK4/Torch6、固定物理FD2、2虚拟状态、3一般dot/3差阵/3dtype1参考、0参数安装/候选前向/ODE/训练。whole 22.094s，worker 18.672s，退出读回 1.266s；源准备wall 228.891s含probe 1.625s，传输 4.578s另计。输入哈希1894594577字节、29输出/25691字节，RSS峰7925415936字节，CUDA allocated/reserved 1109333504/1149239296字节，内外family观测分别保留，见[完整账本](../../logs/c010_warm_right_D2_attribution_complete_JSON_20261111_v1/all_cost_time_and_calls.json)。源准备wall含协调超过180s，传输预检180s门通过，两者分计未隐去。

模型参数/buffer/gradflags/cache/hooks/platform、Python/NumPy/CPU/CUDA RNG和flags恢复；原全modelSHA精确、typed恢复后一次发布/native双0/未强退/noalive29SHA/8116旧绑定。无默认推理或Git改动。

## 唯一下一步

`SAVED_CW_WARMACC_POSITIVE_LOWERBOUND_VIA_ACTUAL_ACC_STEP_GEOMETRY`：先用现存合法标量和Cauchy界，检验能否认证Cw·W>0；这将筛查暖Acc下降本身是否也可局部帮助Cw，避免从不利成对方向直接归咎−W。严格包住旧Acc位移量化偏差、raw δ·A归约误差和A/W角距离；充分界失败不判实际冲突或不可行。0模型数组/新dot/AD/FK，新stdlib30/24/6完整单元，未发预算未启动。[完整下一单元](../../logs/c010_warm_right_D2_attribution_complete_JSON_20261111_v1/next_single_unit.json)。
