# C-010 结果与讨论 v201

2026-11-10；承接[v200](2026-11-10-c010-results-discussion-draft-v200.md)。**移除共享Spine分量、原样保持右臂3/4/5的实际AA位移，全部左侧world/vector/cos精确回到基点，右freeD2收益仍保留约79.424%。** 因果消融假说通过；但右侧仍有8项可分辨退化，不能称联合质量改善。

## 同一分量对照与因果范围

固定身份`SHARED_ANCESTOR_AA_STEP_ABLATION_RIGHT_EXCLUSIVE_COMPONENTS_HELD_FULL_COST_OR_CLOSE`。同原checkpoint/config/YZ/sem/person/t=.25/cold0warm20/eval+grad-enabled，2个原native基点root；原native306/目标/prefix精确复现。1次物理AA VJP重构v200梯度/完整端点/实际delta/基点SHA全部精确相同，**完整旧端点只作SHA控制，0次FK或评分重跑**。完整旧306/30cos直接复用合法v200已发布读出。

源拓扑与运行时父链共同确认：双手可变共享位置祖先仅Spine=0，右独有RShoulder/RArm/RArm1=3/4/5，手自身局部旋转不影响其位置。梯度在右位置祖先[0,3,4,5]外精确为0。新端点仅freeframes/joints[3,4,5]取原完整端点表示值，其它取基点；右345实际分量精确保持、共享0位移精确为0、prefix/target/cold固定，**不重新归一化**。实际AA L2由.0009999999999999892降至.0008910662860328071rad，非等范数对照。

原完整步存在左侧退化；这次移除共享分量使**38个左world/vector成本、15个左cos记录（含cold和warm）全部精确baseline**。在保持右345分量的此对照中，左侧变化来自共享Spine分量的作用；移除同时撤销左侧原本改善，不是所有左质量净收益。结论限本次输出空间分量干预，不推历史FM、训练机制、全G参数候选或任意基点方向。

## 右freeD2收益保留

| canonical SciPy量 | m/s² |
|---|---|
| baseline成本 | 1.7227179600325528 |
| 原完整步成本（复用） | 1.6054615771017908 |
| 去Spine成本 | 1.629588055799419 |
| 原完整步raw收益 | .11725638293076202 |
| 去Spine raw收益 | .09312990423313394 |

去Spine预测raw RMS5.548893492170472、GT3.919305436371053m/s²；Torch成本1.629588055799419与canonical相同，验证容差1.639588055799419e−8单列。阈值.5冻结未改；每端点使用原诊断padding1.732717960032553e−8，Float/80位有向Decimal四项结果：

| 量 | Float诊断区间 |
|---|---|
| 原完整步收益 | [.11725634827640218,.11725641758512186] |
| 去Spine收益 | [.0931298695787741,.09312993888749378] |
| 去Spine收益−半原收益 | [.03450166078621316,.03450176474929271] |
| 保留份额 | [.7942411297971542,.7942421903500143] |

半收益假说true。诊断padding来自原samepoint验证guard，**不是严格真实算术误差界**；不将79.424%称共享Spine的唯一物理因果份额或等范数优化效率。此次直接减少了“左侧代价是否只是右臂独有位移必然牵连”的不确定性；右独有分量的收益与右侧退化仍共存。

## 完整306/30cos及尚存退化

相对原baseline：**14 DOWN /8 UP /3非零UNRES /281 EXACT**，raw16降/9升。30cos为9右侧升/0降/21exact/0unknown，所有左记录精确不变。cosine升不保证幅度、速度或协调改善。

| 8个原分辨率退化key | baseline成本 | 去Spine成本 |
|---|---|---|
| GT20_std002/world/RightHand/all34/pair_RMS | 2.5170930046861777 | 2.517928972000261 |
| GT20_std002/world/RightHand/all34/pair_max | 3.6537716079034404 | 3.67145644443152 |
| GT20_std002/world/RightHand/free_internal/pair_RMS | 2.418548808339944 | 2.420711629427295 |
| GT20_std002/world/RightHand/free_internal/pair_max | 3.264513478391347 | 3.2821983149194267 |
| GT20_std002/world/RightHand/all34/derivative1 | 0.038668590350676546 | 0.03945748619523304 |
| GT20_std002/world/RightHand/free_internal/derivative1 | 0.07346511852035403 | 0.07480358219199734 |
| GT20_std002/world/RightHand/prefix_crossing/derivative1 | 0.2997647622875358 | 0.29989584199043895 |
| GT20_std002/world_vector/RightHand/prefix_crossing/derivative1 | 0.32905440097956495 | 0.3291343700417009 |

四右幅度均原UNDER并进一步缩小：all34 pairRMS raw10.081906617900204→10.08107065058612cm、GT12.598999622586382；all34/free pairmax raw21.85032938370911→21.83264454718103cm、GT分别25.50410099161255/25.114842862100456；free pairRMS raw10.78487147174543→10.782708650658078cm、GT13.203420280085373。

速度存在不同失配方向：右all34 D1 raw.32774076776961036→.32695187192505387m/s、GT.3664093581202869；free D1 raw.49315535593992893→.4918168922682856、GT.566620474460283，均原UNDER再降；crossing D1则原OVER .36064033259291906→.3607714122958222、GT.06087557030538324。D2原OVER下降与D1/幅度UNDER加重并存，不能以更少动或低D2成本宣称联合改善。原raw pose3从.017965619063139295→.01796577366847103rad增加未过原guard，保持UNRESOLVED。

相对原完整步：22 DOWN /19 UP /4非零UNRES /261 EXACT，raw24降/21升。19项变差完整列出，明确保留“撤销原改善”代价：

| 与原完整步比较变差key | 原完整步成本 | 去Spine成本 |
|---|---|---|
| GT20_std002/world/LeftHand/all34/pair_RMS | 0.23909072860289582 | 0.2391397122937864 |
| GT20_std002/world/LeftHand/all34/pair_max | 0.5674336969591645 | 0.5678257878194586 |
| GT20_std002/world/LeftHand/free_internal/pair_RMS | 0.010298826842493725 | 0.010482977895656997 |
| GT20_std002/world/LeftHand/free_internal/pair_max | 0.02800534164277968 | 0.028876023419956987 |
| GT20_std002/world/LeftHand/prefix_crossing/derivative1 | 0.10633040025503698 | 0.10639771584438185 |
| GT20_std002/world/LeftHand/prefix_crossing/derivative2 | 2.986177602898977 | 2.9877635688347897 |
| GT20_std002/world/LeftHand/prefix_crossing/derivative3 | 66.3484738401913 | 66.3902685746553 |
| GT20_std002/world/RightHand/all34/derivative2 | 1.0844108528372076 | 1.0955250774821566 |
| GT20_std002/world/RightHand/free_internal/derivative2 | 1.6054615771017908 | 1.629588055799419 |
| GT20_std002/world/RightHand/all34/derivative3 | 37.789891233961384 | 38.11118795700584 |
| GT20_std002/world/RightHand/free_internal/derivative3 | 81.3866968825256 | 82.17007885209347 |
| GT20_std002/world_vector/LeftHand/prefix_crossing/derivative2 | 5.067107818135741 | 5.068825000723196 |
| GT20_std002/world_vector/LeftHand/prefix_crossing/derivative3 | 106.01311571912562 | 106.06560932535452 |
| GT20_std002/world_vector/RightHand/all34/derivative1 | 0.17725340756725944 | 0.17763637122356338 |
| GT20_std002/world_vector/RightHand/free_internal/derivative1 | 0.2672435060481566 | 0.2678942126239024 |
| GT20_std002/world_vector/RightHand/all34/derivative2 | 3.4258353478555943 | 3.439892151898468 |
| GT20_std002/world_vector/RightHand/free_internal/derivative2 | 5.012291082424598 | 5.038353352428828 |
| GT20_std002/world_vector/RightHand/all34/derivative3 | 87.53373260680928 | 87.94477293391984 |
| GT20_std002/world_vector/RightHand/free_internal/derivative3 | 127.51115324896308 | 128.32169398562596 |

该比较不是独立样本或整体更优证明。原native9/E仍为held-model复制负控制，非消融端点neural损失重算；无模型更新、自然度NOT_MEASURED、语音/身体/表情协调NOT_ESTABLISHED。

## 全部代价与恢复

仅固定192.168.50.158/WIN-V3J7UIJ7742/Administrator及原指纹，启动前独立运行态只读核验无活动研究Python，准备耗时2.313秒另列。4源绑定审查、8gate/16消融后端负fixture、23直接字面读引用及逐一删绑定负fixture均通过后一次激活。原native/成本/读取/helper AST逐项与成功v200精确相同；新增工程只验证受影响部分，0本机科学内核。

新180whole/150worker/15exit；CPU4/RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32GiB/freeGPU10RAM16disk48/prep180分计。whole **13.485秒**、worker **10.235秒**、退出回读 **1.329秒**、本次准备传输 **4.000秒**；前述运行态准备probe单列不混入研究。本机工程/协调/审查/发布未全计时非零，旧3小时余额不carry。

模型1/checkpoint1/features1包4数组/labels1包7数组/新固定random2/native2/物理AAAD1/SciPyFK7/TorchFK6/1消融端点；0旧完整端点FK/readout、0 G参数AD/拷入/恢复/优化/训练/持久更新，原12物理FD门复用0新FD。输入哈希3776834661bytes；completion前输出445203、17回读总448534bytes；RSS采样峰2182844416、最终2182471680bytes；CUDAallocated峰741549568/reserved765460480bytes；worker/external family峰18847240178/18846681852bytes分列。

模型SHA前后`47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`相同，params/buffers/requiresgrad/emptygrad、Python/NumPy/CPU/CUDA RNG/flags/platform cache恢复，finalfamily PASS/native双0/无强停/noalive/17输出SHA通过。5694条继承绑定逐字保留，旧权重数据/SHA/STOP/claim/未知计数、I/AT/讨论v5不变；旧v194/v188/原neural未知不回填。当前无活动worker/队列/预算余额，不改默认推理、不commit/push或操作其它主机。

## 唯一下一步

`RIGHT_EXCLUSIVE_AA_NINE_REGRESSION_FIRSTORDER_VS_FINITE_CAUSAL_AUDIT_OR_CLOSE`：剩余8个可分辨退化在移除共享分量后仍存在，优先区分它们是否已在本次**同一实际右345位移的一阶响应中出现**，或需有限余项解释；额外raw未分辨pose3一并审计，不升级为已解决退化。

固定九原cost：4幅度all/free RMS/max、3速度all/free/crossing、crossing D1向量RMS、pose3。一次新同原native基点2root/物理D2 VJP重构梯度/消融endpoint与delta SHA仅身份控制，不再FK/评分v200或v201旧有限端点，复用本轮完整306/30cos。最多九新增物理AA VJP/九实际delta dot（总AAAD≤10），0参数G AD；原prefix与右345支持限定，所有typed cost同基点数值/单位/abs分支先验证。

max活动pair及gap按原定义资格；无法证明可微/活动唯一时发布UNKNOWN，不选任意subgradient。旧同目标物理FD资格仅在来源/基点/定义精确同一时复用，否则预冻结两个中心FD剂量1e−5、3e−6rad及按源推导容差，每目标最多4扰动数组、全9最多36数组/36额外TorchFK。容差不得见结果调节。每项实际有限变化、一阶量、有限减一阶余项及原306 guard同时给Float80Decimal资格；检验8项是否均一阶正增加超过原guard，pose3仍单列raw未分辨。余项不独占曲率、历史FM或模型原因。

完整native/重构/九目标ADdot/资格/全部代价/共同finally一单元实现后激活，4绑定审查及readclosure/selfread/errortruth/backend/typedloss/support/tie/actualdelta负fixture。新<=180whole150worker15exit原CPU4RSS16CUDA10/11input8output4单1family32/freeGPU10RAM16disk48/prep180分计、forecast≤60worker；总TorchFK≤42/SciPy≤4/AAAD≤10/dot9/FDarray≤36，0新优化方向/有限质量端点/参数候选训练。资格不足发布未知收束，不换目标/剂量方向，不修补失败worker。此发布不发下一预算；原模型/状态/SHA/resources/native/noalive完整退出。

证据：[消融效应](../../logs/c010_shared_Spine_ablation_CPU_20261110_v1/readback/shared_Spine_ablation_effect.json)、[完整306](../../logs/c010_shared_Spine_ablation_CPU_20261110_v1/readback/all306_comparison.json)、[与原完整步比较](../../logs/c010_shared_Spine_ablation_CPU_20261110_v1/readback/all306_versus_full_comparison.json)、[30cos](../../logs/c010_shared_Spine_ablation_CPU_20261110_v1/readback/all30_cosine_comparison.json)、[全部代价](../../logs/c010_shared_Spine_ablation_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_shared_Spine_ablation_complete_JSON_20261110_v1/final_state.json)。
