# C-010 结果与讨论 v203

2026-11-10；承接[v202](2026-11-10-c010-results-discussion-draft-v202.md)。**一次右345物理AA补偿提议通过十项实际一阶后验与原范数上限，十目标有限成本也全部下降；但完整306出现两项跨边界D3退化，D2半收益目标小幅未达，冻结假说false，该固定提议关闭。** 不调权重/剂量重跑，不称联合质量改善或右物理空间不可行。

## 原生身份与一次提议

`RIGHT345_TEN_COST_MIN_NORM_COMPENSATION_SINGLE_PROPOSAL_FULL306_FINITE_OR_CLOSE`；原checkpoint/config/YZ/sem/person/t=.25/cold0warm20/eval+grad-enabled/native2root/baseline306精确不变。detach的物理AA表示值来自原FP32affine再cast64；10物理AA梯度（D2+九原成本）SHA及typedpoint/原18个方向FD资格精确复用，不重测旧响应假说或旧有限端点。**旧FD只验证旧v201方向，不是新方向的全梯度误差证书**。

仅freeframes/right345的126坐标，Spine和其它坐标固定。新10×10 Gram55独立项逐点积Float80Decimal资格；完整梯度bank与mask后126值及SHA已单独保存，可供后续合法分析，非模型权重更新。两max按精确逐字节相同梯度合并成9个求解器代表行，取更强归一化目标；全部10原行仍后验核验。

每行按物理梯度范数归一化，九保护目标2原guard，D2提议目标=.5*v201有限收益+2D2guard。一次SLSQP从零初始、非负系数、max64/ftol1e−12，最小.5*cTGram*c，约束Gram*c≥归一化目标；实际15迭代/15函数/15Jacobian调用，0.157秒含在worker内，无重启/裁剪/重缩放。success仅提议状态，不是最优或可行证书。

实际表示AA delta L2=0.0007557272009436468rad，小于原cap=.0008910662860328071rad；范数平方Float/Decimal及十原成本实际delta dot均通过预冻结后验后，才评分一个新物理端点。全模型参数G AD/拷入/训练0，原闭合参数路线不重开。

## 十项后验与有限收益

保护九项一阶上端≤−原guard；D2一阶上端≤−(.5旧收益+原D2guard)。下表保留每行原单位，不混合成本求总分，完整JSON有双精度区间/目标/范数控制：

| 原key | 实际表示一阶变化区间 | baseline成本 | 新端点成本 |
|---|---|---|---|
| GT20_std002/world/RightHand/free_internal/derivative2 | [-0.046929495708573986, -0.04692949570857303] | 1.7227179600325528 | 1.6761679560677334 |
| GT20_std002/world/RightHand/all34/pair_RMS | [-0.003870417225349797, -0.003870417225349713] | 2.5170930046861777 | 2.5132164174861877 |
| GT20_std002/world/RightHand/all34/pair_max | [-0.012252460852196034, -0.012252460852195762] | 3.6537716079034404 | 3.64151934566188 |
| GT20_std002/world/RightHand/free_internal/pair_RMS | [-0.008818445337886558, -0.008818445337886394] | 2.418548808339944 | 2.4097172355006027 |
| GT20_std002/world/RightHand/free_internal/pair_max | [-0.012252460852196034, -0.012252460852195762] | 3.264513478391347 | 3.252261216149787 |
| GT20_std002/world/RightHand/all34/derivative1 | [-2.7733718070180076e-05, -2.773371807017709e-05] | 0.038668590350676546 | 0.03863569009093121 |
| GT20_std002/world/RightHand/free_internal/derivative1 | [-5.8186886717262545e-05, -5.818688671725798e-05] | 0.07346511852035403 | 0.07339826667065746 |
| GT20_std002/world/RightHand/prefix_crossing/derivative1 | [-0.0002026527662688241, -0.00020265276626881733] | 0.2997647622875358 | 0.29956292929508355 |
| GT20_std002/world_vector/RightHand/prefix_crossing/derivative1 | [-8.581088019579874e-05, -8.581088019579526e-05] | 0.32905440097956495 | 0.32896954116090993 |
| GT20_std002/pose/3 | [-2.5327227813923728e-05, -2.5327227813923392e-05] | 0.017965619063139295 | 0.017940830035499348 |

**十目标有限成本全部DOWN**，包括原四幅度、速度/跨边界D1向量及pose3。这反驳“v201八项右退化对任何右345方向都不可避免”的过强推断；本轮没有宣称先前提出过该全局结论，也不证明全306可行。

D2原cost1.7227179600325528→1.6761679560677334，收益区间[.046550003964819446,.04655000396481946]m/s²；旧消融收益[.09312990423313393,.09312990423313396]。新收益减半旧收益=[−1.4948151747538886e−5,−1.494815174749725e−5]，严格冻结半收益条件false，未事后放宽。该差值小于原D2 guard .0001822717960032553，**不升级为新的已分辨动作质量下降**；假说的严格预设条件与质量分辨率分列。新一阶收益约.0469294957虽通过保护余量，未保证有限半收益。

## 全306、边界退化与cosine

完整读出**20 DOWN /2 UP /3非零UNRES /281 EXACT**，raw22降/3升。全部raw增加与cosine下降位于prefix_crossing；其余306成本没有raw增加，但这只是该物理输出读出，不是自然度/协调/模型质量证明。

| 原key | baseline成本 | 新成本 | 原分辨状态 |
|---|---|---|---|
| GT20_std002/world/RightHand/prefix_crossing/derivative3 | 107.48562150262192 | 107.57491311337283 | UP |
| GT20_std002/world_vector/RightHand/prefix_crossing/derivative2 | 6.086413909394596 | 6.08651140878495 | UNRESOLVED |
| GT20_std002/world_vector/RightHand/prefix_crossing/derivative3 | 139.9628024538656 | 140.07187935872156 | UP |

两项resolved退化为右crossingD3范数差与向量残差RMS。前者107.48562150262192→107.57491311337283m/s³（raw136.8432641075044→136.93255571825532、GT29.35764260488249）；后者139.9628024538656→140.07187935872156m/s³。第三项右crossingD2向量RMS6.086413909394596→6.08651140878495m/s²仅raw增加，仍UNRESOLVED；相应D2范数误差反而下降，不能以范数拟合替代向量/方向。

30cos为6右升/3右crossing降/21exact/0unknown，三下降完整保留：

| tuple | baseline κ | 新κ | Δκ | 样本数 |
|---|---|---|---|---|
| GT20_std002/RightHand/prefix_crossing/derivative1 | 0.580538167974188 | 0.5788192668337994 | -0.00171890114038864 | 1 |
| GT20_std002/RightHand/prefix_crossing/derivative2 | 0.6737543522606873 | 0.6735003073109859 | -0.0002540449497013819 | 2 |
| GT20_std002/RightHand/prefix_crossing/derivative3 | -0.00020360949903420314 | -0.0009621093858616376 | -0.0007584998868274344 | 3 |

三个分别只有1/2/3跨边界样本，非free_internal段内主因证据。左world/vector/cos与cold精确baseline，prefix/target固定。原native9/E明确复制为held-model负控制，非新几何端点neural loss重算。即使十保护目标变好，**3个rawUP及3个cos下降阻止联合不退化/质量宣称**；完整冻结假说还因两resolvedUP与半收益未达而false。此固定提议关闭，不重缩放/扩基修补。

## 全部代价与恢复

仅固定192.168.50.158主机账户/原指纹；启动前无研究Python，probe准备2.328秒另列。4源绑定审查/8gate/16补偿负fixture/25字面读引用删除负fixture与5个NumPy/SciPy optimizer源码/原生库SHA通过；实际NumPy1.26.4/SciPy1.13.1。原native/FK/typedcost/pose AST精确保留。0本机科学内核。

新180whole/150worker/15exit；CPU4/RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32GiB/freeGPU10RAM16disk48/prep180分计。whole **13.937秒**、worker **10.750秒**、退出回读 **1.328秒**、准备传输 **4.438秒**；probe单列，SLSQP .157秒在worker内不重复加总。本机工程/协调/审查/发布未全计时非零，旧3小时不carry。

模型1/checkpoint1/features1包4数组/labels1包7数组/random固定2/native2；物理AA AD10/Gram55+实际postdot10/范数平方1/SLSQP1×15迭代/1物理提议状态与1几何端点/SciPyFK5/TorchFK6/向量tuple48。Gram/post计数不包含求解器内部矩阵运算，其nfev/njev/trajectory单列。0新FD、旧有限端点FK/readout、候选NN/G参数AD/拷入/恢复/torchoptimizer训练/持久更新。输入哈希3777421857bytes；completion前输出454713、18回读总458329bytes；RSS采样峰2189115392、最终2188292096bytes；CUDAallocated峰741549568/reserved765460480bytes；worker/external family峰18847541013/18846691647bytes分列。

模型SHA前后`47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`相同，params/buffers/requiresgrad/emptygrad、Python/NumPy/CPU/CUDA RNG/flags/platform cache恢复，finalfamily PASS/native双0/无强停/noalive/18输出SHA通过。5820继承绑定逐字保留，所有旧数据权重/SHA/STOP/claim/未知计数、I/AT/讨论v5不变；旧v194/v188/原neural未知不回填。无活动worker/队列/余额，不改默认、不commit/push、不操作其它服务器。

## 唯一下一步

`PREFIX_CROSSING_D3_FIRST3_SUPPORT_AND_CONDITIONAL_POSITION_BOUND_OR_CLOSE`：不修补关闭提议，先用**源依赖与既有标量**定位剩余边界问题。固定prefix20、原np.diff与crossingmask：D1 starts19，D2 starts18/19，D3 starts17/18/19。每帧FK不混合时间，prefix位置0..19固定后，crossingD3只可能依赖前三个自由位置20/21/22；晚帧23..33排除。冻结B1=[1]、B2=[[1,0],[-2,1]]、B3=[[1,0,0],[-3,1,0],[3,-3,1]]，用整数det1/平方和30控制；向量场不变才由可逆性推出三点不变，标量RMS/cost/cos不变不等于未移动。

真实算术扩展上，三样本RMS范数差或向量残差成本变化满足`Δcost²≤10/h3²*||δP20:22||F²`，h3为实现中float(1/15)**3表示值，理想15³另列，不伪称浮点系数恰为3375。对两resolvedD3的既有表示标量推条件必要位置平方下界；另做“若每端点标量误差≤原guard”的假设敏感性，明确原guard不是认证误差界，**不称实际位置距离已测得或严格下界**。源图可排除晚帧造成这些输出变化，但不归因neural时序Jacobian/历史FM或曲率。

一单元完成提取/源证明/Float80Decimal/角色负fixture与全部状态代价，0新模型AD/FK/FD/QP/端点/旧点重评。3绑定审查+gate/source角色负fixture先过，新≤30whole15worker15exit/soft12，CPU1/RSS256MiB/input4MiB/output单总1MiB/family32/freeRAM16disk48/prep180分计，无CUDA/数值库导入，PythonRNG未变/资源/noaliveSHA退出，失败不可变不重试。本轮不发下一预算；完整现有收益退化/关闭提议和所有未知保持。

证据：[一次提议](../../logs/c010_right345_compensation_CPU_20261110_v1/readback/single_SLSQP_proposal.json)、[实际十项后验](../../logs/c010_right345_compensation_CPU_20261110_v1/readback/actual_endpoint_postverification.json)、[有限假说](../../logs/c010_right345_compensation_CPU_20261110_v1/readback/finite_hypothesis.json)、[完整306](../../logs/c010_right345_compensation_CPU_20261110_v1/readback/all306_comparison.json)、[30cos](../../logs/c010_right345_compensation_CPU_20261110_v1/readback/all30_cosine_comparison.json)、[保存的物理梯度bank](../../logs/c010_right345_compensation_CPU_20261110_v1/readback/right126_gradient_bank.json)、[全部代价](../../logs/c010_right345_compensation_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_right345_compensation_complete_JSON_20261110_v1/final_state.json)。
