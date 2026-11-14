# C-010 结果与讨论 v202

2026-11-10；承接[v201](2026-11-10-c010-results-discussion-draft-v201.md)。**右侧8项已分辨退化全部在同一实际右345 AA位移的一阶响应中已明确增加，并超过原306 guard；不能只归因于有限步非线性。** 九项目标及18个差分门全部合格。额外pose3一阶负、有限raw正发生反转，但增量仍未过原guard，保持UNRESOLVED，不升级动作质量结论。

## 同一位移、类型与完整控制

身份`RIGHT_EXCLUSIVE_AA_NINE_REGRESSION_FIRSTORDER_VS_FINITE_CAUSAL_AUDIT_OR_CLOSE`。原checkpoint/config/YZ/sem/person/t=.25/cold0warm20/eval+grad-enabled/native2root，基点306/预测/目标/prefix与v200、v201及原基线精确相同。原FP32物理affine表示值cast64，warmAA独立detach叶；一次D2 VJP与原梯度SHA相同，按原操作顺序重构完整旧端点及v201右345消融端点/实际delta，SHA全精确；**0旧有限端点FK/readout，0新有限质量端点/优化方向/参数候选**。实际delta L2=.0008910662860328071rad，支持仅freeframes/右345的126坐标，Spine和其它坐标固定。

固定九原cost：四右幅度all/free RMS/max、三右D1 all/free/crossing、右crossingD1向量RMS、rawpose3。每项同点typed cost与canonical数值/单位/abs分支核验；四幅度及all/free D1均UNDER，crossing D1 OVER，向量项为非零残差范数；pose3对应RShoulder/14自由帧的原局部旋转RMS与Log资格。crossing D1仅1边界样本，不当FM段内主因。

两个max的唯一活动对均为**帧20/27**；all34 gap=.9429149289172543cm、free gap=1.1776869701231334cm，均超过gap guard2.28503293837091e−6cm，nearmax=1；四FD点活动对不变。两max全4794坐标梯度SHA完全相同`91668f8f64e6ca7d3e9474130cb70d917a639015f9c801aff9df9d3b42f9a79c`，它们的GT常数/原guard不同，仍保留两约束而不当独立方向。

九新增物理AA VJP仅对叶求导，0模型参数G AD；每项与同一实际delta点积。4个共享物理扰动数组（±1e−5、±3e−6rad，方向为actualdelta/其范数）供全部九目标验证，36标量值/18中心FD门全部通过、分支不变。容差沿用绑定源`omitted_geometry_derivative_gates`的**1e−4+1e−3|AD/rad|**，见结果前冻结，未改剂量/目标/分支。既有12FD门计数是原通路继承资格，本次九目标另由这18门验证，没有冒充复用旧无关FD。

## 一阶与有限变化完整表

对126个实际非零支持坐标，表示出的gradient×delta逐项Float向外求和及80位有向Decimal独立求和；与既有canonical finite变化相减，所有六字段/闭合区间资格通过。下表每行保留自身单位，不跨单位池化：

| 原key | 单位 | 表示一阶变化区间 | 既有有限变化区间 | 有限减一阶余项区间 | 原306 guard |
|---|---|---|---|---|---|
| GT20_std002/world/RightHand/all34/pair_RMS | cm | [0.000845160545335992, 0.0008451605453360147] | [0.0008359673140834188, 0.0008359673140834191] | [-9.193231252595855e-06, -9.193231252572975e-06] | 0.0002617093004686178 |
| GT20_std002/world/RightHand/all34/pair_max | cm | [0.017684300532772482, 0.017684300532772923] | [0.017684836528079725, 0.01768483652807973] | [5.359953068016786e-07, 5.359953072492375e-07] | 0.0003753771607903441 |
| GT20_std002/world/RightHand/free_internal/pair_RMS | cm | [0.0021853891485434577, 0.002185389148543516] | [0.0021628210873512184, 0.0021628210873512192] | [-2.256806119229748e-05, -2.2568061192238493e-05] | 0.0002518548808339944 |
| GT20_std002/world/RightHand/free_internal/pair_max | cm | [0.017684300532772482, 0.017684300532772923] | [0.017684836528079725, 0.01768483652807973] | [5.359953068016786e-07, 5.359953072492375e-07] | 0.00033645134783913476 |
| GT20_std002/world/RightHand/all34/derivative1 | m/s1 | [0.0007995968586729905, 0.0007995968586730068] | [0.0007888958445564919, 0.0007888958445564921] | [-1.070101411651493e-05, -1.0701014116498446e-05] | 1.3866859035067656e-05 |
| GT20_std002/world/RightHand/free_internal/derivative1 | m/s1 | [0.0013562920268436487, 0.0013562920268436803] | [0.0013384636716433083, 0.0013384636716433087] | [-1.7828355200372055e-05, -1.7828355200339955e-05] | 1.7346511852035406e-05 |
| GT20_std002/world/RightHand/prefix_crossing/derivative1 | m/s1 | [0.0001309301371349735, 0.00013093013713498012] | [0.00013107970290315849, 0.00013107970290315854] | [1.4956576817836111e-07, 1.49565768185029e-07] | 3.997647622875358e-05 |
| GT20_std002/world_vector/RightHand/prefix_crossing/derivative1 | m/s1 | [7.978879391351361e-05, 7.978879391351696e-05] | [7.996906213592057e-05, 7.99690621359206e-05] | [1.8026822240361278e-07, 1.8026822240698741e-07] | 4.2905440097956494e-05 |
| GT20_std002/pose/3 | rad | [-6.100168432852976e-07, -6.100168432851674e-07] | [1.5460533173486388e-07, 1.5460533173486393e-07] | [7.646221750200312e-07, 7.646221750201616e-07] | 1.179656190631393e-05 |

一阶诊断区间还增加`actualnorm*(1e−4+1e−3|AD/rad|)`的冻结FD验证padding；8个resolved行即使加此padding，`linear−originalguard`下端仍正，假说true。原guard=1e−5+1e−4|baselinecost|未放宽。**FD容差及其padding是诊断资格，不是认证真实内核/梯度误差界**；Float/Decimal包络只覆盖表示值算术，不把AD当字面FP32舍入函数导数。

四RMS/velocity主体余项有负补偿，两个max及crossing两项余项正；八项均无需借助“只有有限非线性才变坏”的解释，一阶约束遗漏已足以给该方向的不利响应。不能据此断言其它补偿方向不存在，或把余项独占为曲率/历史FM/训练根因。

## pose3反转与证据边界

pose3一阶=[−6.100168432852976e−7,−6.100168432851674e−7]rad；带诊断padding仍负。既有有限raw变化=[1.5460533173486388e−7,1.5460533173486393e−7]rad，有限减一阶=[7.646221750200312e−7,7.646221750201616e−7]rad；原guard1.179656190631393e−5rad。因此有表示出的一阶/有限符号反转，**raw有限增量仍UNRESOLVED**，并非新的已分辨姿态退化或完整动作质量证据。它说明仅一阶不增加也不能担保有限raw不增加，下一补偿方案须有实际有限读出。

原v201完整306仍14DOWN8UP3非零UNRES281EXACT/raw16降9升，30cos9右升21exact；与full22DOWN19UP4非零UNRES261EXACT等代价原样保留。原native9/E held-model复制语义不变，未重算新的物理端点neural损失；新质量观测0。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNGflags未知，旧G候选和关闭域均不重开。

## 全部代价与恢复

固定192.168.50.158/主机账户/原指纹；独立运行态probe无活动研究Python、准备2.328秒另列。4绑定审查/8gate/19 typed源负fixture/24直接字面依赖删除负fixture通过后一次激活。max/pose/native/FK/原cost AST精确保留，只验证本次受影响通路；0本机科学内核。

新180whole/150worker/15exit；CPU4/RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32GiB/freeGPU10RAM16disk48/prep180分计。whole **13.438秒**、worker **10.640秒**、退出回读 **1.219秒**、准备传输 **4.391秒**，前述probe单列。本机工程/协调/审查/发布未全计时非零，旧3小时不carry。

模型1/checkpoint1/features包1数组4/labels包1数组7/random固定张量2/native2；物理AA AD10（D2身份1+九目标9）、实际dot9、共享FD数组4/标量36/门18、SciPyFK4/TorchFK9、native向量tuple30。0旧有限端点FK/readout、0新优化方向/有限质量端点/G参数AD/拷入/恢复/优化训练/持久更新。输入哈希3777092107bytes；completion前输出248779、11回读总252225bytes；RSS采样峰2183438336、最终2182344704bytes；CUDAallocated峰741549568/reserved765460480bytes；worker/external family峰18847373728/18846485544bytes分列。

模型前后SHA`47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`相同，params/buffers/requiresgrad/emptygrad、Python/NumPy/CPU/CUDA RNG/flags/platform cache恢复，finalfamily PASS/native双0/无强停/noalive/11输出SHA通过。5760继承绑定逐字保留，所有旧数据权重/SHA/STOP/claim/未知计数及I/AT/讨论v5保持；v194/v188/原neural未知不回填。无活动worker/队列/余额，不改默认、不commit/push、不操作其它服务器。

## 唯一下一步

`RIGHT345_TEN_COST_MIN_NORM_COMPENSATION_SINGLE_PROPOSAL_FULL306_FINITE_OR_CLOSE`：新直接证据已把8项一阶遗漏补齐，转一个**物理右345空间的补偿提议及完整有限验证**；旧参数G路线保持关闭。

同新原生基点2root，10物理AA梯度（D2+本次九cost）只重构为新Gram/方向输入，九梯度SHA、D2 SHA及已通过的源/分支/18FD控制须精确复用，不重做已完成九项假说或旧有限端点评分。仅freeframes/右345的126坐标，Spine固定。10×10 Gram55独立项Float80Decimal资格；精确逐字节相同的max梯度可在solver合并并保留更严格归一化目标，全部十原行仍须后验核验。

每行按物理梯度范数归一化，九保护目标=2原guard；D2提议目标=.5*v201既有有限收益+2D2guard。**一次**SLSQP最小范数非负组合提议（初始零、max64iteration、ftol1e−12），目标.5*cTGram*c、约束Gram*c≥归一化目标、c≥0，不换初值/权重/剂量/方向、不重缩放。优化success不是证书。构造实际可表示端点delta后，原normcap=.0008910662860328071rad、九保护linear上端≤−原guard、D2linear上端≤−(.5*v201收益+原D2guard)全部先通过；否则不评分新端点，发布失败/未知收束。

若通过，只1新物理AA端点完整306/30cos，native9/E继续明确held-model复制；检验D2有限收益≥.5旧消融收益且306无resolvedUP，所有rawUP/pose/幅度/速度/cos代价仍列出。**任何rawUP均阻止联合不退化或模型质量宣称**，即使resolved-only假说通过。较旧step的收益损失、范数、原始代价完整报告，不因低jerk/loss当改善；有限失败就关闭这份固定提议，不自动扩基。

完整工程/native/Gram/单提议/实际delta后验/完整有限读出/finally同一单元可执行，4绑定审查及duplicate/solvertruth/cap/actualdelta/typedcost/完整306等负fixture先过。新≤180whole150worker15exit原CPU4RSS16CUDA10/11input8output4单1family32/freeGPU10RAM16disk48/prep180分计、forecast≤60worker；AAAD≤10、Gram55+postdot10≤65、一次SLSQP≤64、AA端点≤1/SciPy≤5/Torch≤6/0新FD（精确同源复用本轮18FD）、0旧端点FK/候选NN/G参数AD/训练。完整模型状态/native/noaliveSHA退出、失败不可变不重试，此发布不发下一预算。

证据：[九项审计](../../logs/c010_right_AA_nine_tangent_CPU_20261110_v1/readback/nine_response_audit.json)、[位移SHA](../../logs/c010_right_AA_nine_tangent_CPU_20261110_v1/readback/reconstruction_SHA_control.json)、[完整结果及继承质量](../../logs/c010_right_AA_nine_tangent_CPU_20261110_v1/readback/result.json)、[全部代价](../../logs/c010_right_AA_nine_tangent_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_right_AA_nine_tangent_complete_JSON_20261110_v1/final_state.json)。
