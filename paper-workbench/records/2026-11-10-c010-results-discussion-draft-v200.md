# C-010 结果与讨论 v200

2026-11-10；承接[v199](2026-11-10-c010-results-discussion-draft-v199.md)。**一次新的物理AA输出干预中，正的一阶余项主要来自RMS范数指标几何，FK弦切项为小的负补偿。完整306项出现19项可分辨退化，因此没有联合质量改善。** 这把该新基点/方向/步长的metric-vs-FK未知变成了实测；不回填旧G参数候选或历史FM抖动原因。

## 因果对照与原生执行

冻结身份`NATIVE_BASELINE_SINGLE_PHYSICAL_AA_OUTPUT_STEP_METRIC_VS_FK_REMAINDER_FULL_COST_CAUSAL_UNIT_OR_CLOSE`。原checkpoint/config/YZ/sem/person/t=.25，cold0/warm20，原eval+grad-enabled；2个原native基点root，0候选模型root。原native306与物理AA基点控制逐项精确复现，预测/目标/已知前缀固定。原FP32物理affine先完成，再将表示值精确cast为Float64；detach后的warm物理AA叶仅1次VJP，负梯度归一化，固定请求L2=.001rad，只1方向/1端点，不搜索。实际表示位移L2=0.0009999999999999892rad，一阶量使用实际endpoint−baseline；前缀梯度零且端点前缀精确。

0 G参数VJP/参数拷入/参数恢复/训练更新；模型参数buffers/requiresgrad/emptygrad全不变。原native nine/E明确复制为held-model负控制，**不是物理AA端点重算的neural损失**；完整306是反事实几何读出，不能称新模型全部loss改善。SciPy7/TorchFK6、原12物理FD门复用，0新FD；原生模型1/checkpoint1，feature包1/数组4、label包1/数组7，新固定random张量2。

## 实测分解及范围

v0/v1为同一TorchFP64 lane中右freeD2向量（12×3），r为RMS，a=mean(v0·(v1−v0))/r0，l=⟨gAA,实际δAA⟩。

`Rtotal=r1−r0−l; Rmetric=r1−r0−a; RFK=a−l; Rtotal=Rmetric+RFK`。

baseline raw5.642023396403602→endpoint5.524767013472851、GT3.919305436371052 m/s²，两端OVER。原cost1.7227179600325502→1.6054615771017988；canonical SciPy endpoint1.6054615771017908，验证容差1.6154615771017988e−8单列。a=−.11818366135350858，l=−.11818213795090962 m/s²。

| 量 | Float向外包络（m/s²） |
|---|---|
| raw变化r1−r0 | [−.11725638293075137,−.11725638293075134] |
| 总有限减AA一阶余项 | [.0009257550201582503,.0009257550201582783] |
| metric norm弦余项 | [.0009272784227572077,.0009272784227572357] |
| FK弦减AA切线 | [−.0000015234025989574464,−.000001523402598957446] |
| metric−半总余项 | [.0004644009126780685,.00046440091267811067] |
| 闭合残差 | [−2.808083626737457e−17,2.808083626737457e−17] |

80位有向Decimal六项完整保留，闭合含0。冻结诊断分辨率1.732717960032553e−8下，总正余项明确，metric至少一半假说true；**metric主导、FK小负补偿**，不报告超过100%的排他因果百分比。Float/Decimal只包络表示出的标量算术；原parity guard是诊断验证分辨率，未认证实际完整内核误差。端点OVER也不是整条参数路径证书。结论只适用本次物理AA输出步；非模型Jacobian/历史FM段内主因或旧半G finite失败的归因。

## 全306与30cos：收益和退化同时保留

原分辨率下**21 DOWN /19 UP /8非零UNRES /258 EXACT**，raw26下降/22增加；cold精确不变。原native9/E为复制负控制。最直观的退化是右手幅度原已低于GT，干预后进一步缩小：

| 右手幅度 | baseline raw→endpoint raw（cm） | GT（cm） | 拟合误差baseline→endpoint（cm） |
|---|---|---|---|
| all34 pairRMS | 10.081906617900204→10.080818129997382 | 12.598999622586382 | 2.5170930046861777→2.518181492588999 |
| all34 pairmax | 21.85032938370911→21.829824997311754 | 25.50410099161255 | 3.6537716079034404→3.674275994300796 |
| free pairRMS | 10.78487147174543→10.78202678975775 | 13.203420280085373 | 2.418548808339944→2.421393490327622 |
| free pairmax | 21.85032938370911→21.829824997311754 | 25.114842862100456 | 3.264513478391347→3.2850178647887027 |

左freeD2 raw2.4745230821160287→2.477164659284343、GT.955274460765599 m/s²，误差1.5192486213504297→1.5218901985187439。低右D2成本无法推出幅度或另一侧改善。

19个可分辨退化全部列下（各项保留自身单位，不求混合总分）：

| 原key | baseline成本 | endpoint成本 |
|---|---|---|
| GT20_std002/world/LeftHand/all34/derivative1 | 0.018281450716476425 | 0.01830880249027271 |
| GT20_std002/world/LeftHand/free_internal/derivative1 | 0.03596579163182187 | 0.03605933647301894 |
| GT20_std002/world/LeftHand/all34/derivative2 | 0.651103087930883 | 0.6516659245198277 |
| GT20_std002/world/LeftHand/free_internal/derivative2 | 1.5192486213504297 | 1.5218901985187439 |
| GT20_std002/world/LeftHand/all34/derivative3 | 19.00102999465267 | 19.006654742208696 |
| GT20_std002/world/LeftHand/free_internal/derivative3 | 50.32745623904533 | 50.375741546218094 |
| GT20_std002/world/RightHand/all34/pair_RMS | 2.5170930046861777 | 2.518181492588999 |
| GT20_std002/world/RightHand/all34/pair_max | 3.6537716079034404 | 3.674275994300796 |
| GT20_std002/world/RightHand/free_internal/pair_RMS | 2.418548808339944 | 2.421393490327622 |
| GT20_std002/world/RightHand/free_internal/pair_max | 3.264513478391347 | 3.2850178647887027 |
| GT20_std002/world/RightHand/all34/derivative1 | 0.038668590350676546 | 0.039690259433818764 |
| GT20_std002/world/RightHand/free_internal/derivative1 | 0.07346511852035403 | 0.07520020225271556 |
| GT20_std002/world/RightHand/prefix_crossing/derivative1 | 0.2997647622875358 | 0.29996297798170984 |
| GT20_std002/world_vector/LeftHand/all34/derivative1 | 0.09397629341844657 | 0.09400748246780943 |
| GT20_std002/world_vector/LeftHand/free_internal/derivative1 | 0.12281463451500346 | 0.12288296540116245 |
| GT20_std002/world_vector/LeftHand/all34/derivative2 | 1.9881011919105078 | 1.9886836596919868 |
| GT20_std002/world_vector/LeftHand/free_internal/derivative2 | 2.5015913168907504 | 2.503405065525829 |
| GT20_std002/world_vector/LeftHand/free_internal/derivative3 | 65.89095964930334 | 65.90844394388482 |
| GT20_std002/world_vector/RightHand/prefix_crossing/derivative1 | 0.32905440097956495 | 0.32919786828732683 |

另3个raw增加未过原分辨率：右crossingD2、pose0、pose3，均不隐藏。完整30cos为15升/3降/12exact/0unknown；三个下降为warm LeftHand/all34/D1、all34/D2、prefix_crossing/D1。旧v199右crossingD3诊断字段在本次新干预反而升：−.00020360949903420314→.0020956273229719193，变化+.0022992368220061225；仅3边界样本，不当FM段内证据。窗口和支持重叠非独立样本，自然度NOT_MEASURED，语音/表情/身体协调NOT_ESTABLISHED。

## 全部代价、身份与恢复

仅192.168.50.158，固定WIN-V3J7UIJ7742/Administrator及既有指纹。新180whole/150worker/15exit；CPU4/RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32GiB、startup GPU10/RAM16/disk48GiB、准备180分计，旧3小时不carry。4绑定审查、8gate/12后端源负fixture、22直接字面读引用及逐项删绑定负fixture通过；读闭包不冒充任意动态路径证明。原失败worker不重跑，新增selfread/error先赋值/result+native状态真实守门。

whole **13.109秒**、worker **10.218秒**、退出回读 **1.250秒**、准备传输 **4.438秒**分计；本机工程/协调/审查/发布未完整计时非零。哈希输入3776659754bytes，completion前输出333270、全部16回读336546bytes。RSS采样峰2181890048、最终2181390336bytes；CUDA峰allocated741549568/reserved765460480bytes；worker/external family峰18847032999/18846569864bytes作用域分列。

当前Python/NumPy/CPU/CUDA RNG、flags、platform cache恢复，模型前后SHA相同`47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`，params/buffers/gradflags/emptygrad全不变，finalfamily PASS。native双0、无强停、noalive、16输出SHA回读通过。5632条旧绑定逐字保留，旧I/AT/讨论v5、所有旧收益退化/数据权重/SHA/STOP/claim及未知计数不改；v194 Torch状态、v188及原neural最终RNGflags未知不回填。无活跃worker/队列/预算余额，不改默认推理，不commit/push，不操作其它主机。

## 唯一下一步

`SHARED_ANCESTOR_AA_STEP_ABLATION_RIGHT_EXCLUSIVE_COMPONENTS_HELD_FULL_COST_OR_CLOSE`。新实测干预降低右D2却引发左侧退化，源拓扑给出双手唯一可变共享位置祖先**Spine=0**，右独有祖先**RShoulder/RArm/RArm1=3/4/5**；不含手自身局部旋转。冻结下一因果消融：保持本次右独有表示位移完全相同，只移除共享Spine分量，不重新归一化、不换符号/步长/掩码。范数因移除而下降须明确记录，不称等范数对照。

新同原生基点2root、一次AA VJP重构本次完整梯度/完整端点仅用于SHA精确控制，**不再FK/评分本次完整端点**，完整读出直接复用已发布v200。要求右祖先外梯度零；消融端点仅freeframes/joints3/4/5使用原fullendpoint，其它为baseline，prefix/target固定。一次消融端点全306/30cos（native9/E复制语义不变），左world/vector/cos精确baseline为结构负控制；右freeD2原收益明确后检验至少保留一半，阈值.5，不成立/部分/未分辨均收束，不换方向。右幅度/姿态/表达/全部退化完整保留；不是优化方向搜索、模型质量方案或旧G候选重开。

下一单元完整工程/readclosure/selfread/错误真值/backend/掩码与heldcomponent/no-renormalization负fixture及4绑定审查先通过，最多2native/AAAD1/SciPy7/Torch6/1消融端点，0G参数VJP/拷入训练。新<=180whole150worker15exit、原CPU4RSS16CUDA10/11input8output4单1family32/freeGPU10RAM16disk48/prep180分计，forecast≤45worker，完整finally/noalive/SHA退出，失败封闭不重试。此发布不发下一预算。

证据：[余项与梯度收据](../../logs/c010_AA_remainder_causal_CPU_20261110_v1/readback/metric_FK_remainder.json)、[完整306](../../logs/c010_AA_remainder_causal_CPU_20261110_v1/readback/all306_comparison.json)、[30cos](../../logs/c010_AA_remainder_causal_CPU_20261110_v1/readback/all30_cosine_comparison.json)、[拓扑元数据](../../logs/c010_AA_remainder_causal_complete_JSON_20261110_v1/ancestor_topology_receipt.json)、[全部代价](../../logs/c010_AA_remainder_causal_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_AA_remainder_causal_complete_JSON_20261110_v1/final_state.json)。
