# C-010 结果与讨论 v245：保留旧形状响应时，原暖响应约束仍理想可行

2026-11-11，触发UTC2026-11-10T21:27:16.945Z。接续[v244](2026-11-11-c010-results-discussion-draft-v244.md)。**固定原W响应及旧U1理想S上界后，单位球上Cw最大可达[159.5658319311158,159.56633085226508]，严格高于原U2目标，Htrue。** 因此，在这组表示梯度理想约束下，S牺牲并非必需；不是实际候选、冷C或有限质量证据。

## 冻结目标、构造和完整证书

四组A/S/W/Cw梯度SHA/norm/None及旧Gram别名精确。AA/AS/SS/AW/SW/WW沿用旧U1实数点积区间，CA/CS/CW沿用v240一般3N区间；Cw²沿用旧U2的v239范数源算术假设，没有以冷C自点积代替Cw²。三个exact binary64常数固定：kW=21.856996930673887、kS=4.038565294797598（旧U1理想S上界）、kC=152.09473569638305（旧U2理想Cw目标上界），未搜索或重选。

令M为W/S的2×2 Gram，b=[kW,kS]，c=[CW,CS]，a=[AW,AS]；q=M⁻¹b，z=M⁻¹c，Q=WqW+SqS，D=Cw−WzW−SzS。Q²=bᵀq，D²=CC−cᵀz，α=√((1−Q²)/D²)，理想U=Q+αD满足两个响应与单位范数，在该仿射单位球上最大化Cw。A响应为aᵀq+α(CA−aᵀz)。这是标准正交投影和Cauchy几何，不是新模型结构或定理。

| 量 | Float有向区间 |
| --- | --- |
| det M | [5873673.018483341,5873673.413661214] |
| Q² | [.9957946734829787,.9957947747654385] |
| D² | [355251.4415220142,355251.4655676296] |
| α | [.00010879944796099946,.00010880076184757277] |
| Cwmax | [159.5658319311158,159.56633085226508] |
| Cwmax−kC | [7.471096234732754,7.471595155882029] |
| A响应 | [18.745366911954793,18.745369849222648] |

独立80Decimal嵌于Float区间；sqrt两端平方用exactFraction复核，未假定Decimal.sqrt服从有向rounding。3形式组覆盖Gram逆响应与Cw残差正交、单位范数和Cw极值展开；5有理fixture组覆盖非正交3D精确构造/正负margin、零与负Gram、单位球边界、零残差和错误自范数角色，均通过。[完整几何](../../logs/c010_WS_Cw_reach_JSON_CPU_20261111_v1/readback/fixed_WS_Cw_geometry.json)、[目标](../../logs/c010_WS_Cw_reach_JSON_CPU_20261111_v1/readback/fixed_targets.json)、[资格](../../logs/c010_WS_Cw_reach_JSON_CPU_20261111_v1/readback/geometry_qualification.json)。

## 不确定性减少与代价边界

v244已证明固定U2相对U1有不利一阶S代价；本轮进一步排除了“只要保持这两个暖响应约束就必须牺牲S”的理想几何解释。固定U2的代价与其配方有关，仍不能隔离Cw保护项的独立因果效应。新极值方向A响应低于旧U2理想A响应；只检验A正，尚无冷C充分界。所有结果条件于表示梯度和原Cw范数源假设；没有构造FP64/FP32参数向量、验证实际半径或重评端点。

完整59pairedUP/123rawUP/15cosDOWN、冷RMS UNDER/max OVER与旧I/AT/v5负基线均保留。自然度未测、协调未建立、旧neural最终RNG/flags与STOP未知不变，旧U1/U2继续关闭，无训练或质量准入。

## 全部代价与唯一下一步

一次stdlib worker，3目标/1 Gram逆组/1sqrt/1 Cw极值/1 A响应/3形式/5有理；0模型/数组/实际向量/AD/FK/候选/更新。whole 3.656s、worker 0.969s、独立退出 1.547s；准备wall 74.961s含probe 1.625s，传输 2.297s另计。输入65732字节，15输出/30218字节，RSS峰/最终24670208/24670208字节；内外family分列于[账本](../../logs/c010_WS_Cw_reach_complete_JSON_20261111_v1/all_cost_time_and_calls.json)。4审查/36源码负例/8依赖负例/8门负例，PythonRNG不变/无数值模块/typed资源恢复，native双0/noalive15SHA、8736旧绑定保持；无重试/余额继承/默认推理或Git改动。代码成功不算质量。

唯一下一步 `FIXED_W_S_CW_MAX_A_IDEAL_COLD_C_SUFFICIENT_CERTIFICATE`：在同一W/S/Cw固定目标下，取A最大方向，认证剩余单位球域和冷C的Cauchy单侧充分界，完善五目标理想可行性；2sqrt/3形式/5有理，0实际向量/模型，新固定158 stdlib30/24/6，未发预算未启动。界失败不等于全空间不可行，界通过也不是实际质量。[下一单元](../../logs/c010_WS_Cw_reach_complete_JSON_20261111_v1/next_single_unit.json)。
