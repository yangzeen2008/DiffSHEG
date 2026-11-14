# C-010 结果与讨论 v231：形状补偿收益未形成对单Acc的完整弱支配

2026-11-11，触发UTC2026-11-10T18:51:14.496Z。接续[v230](2026-11-11-c010-results-discussion-draft-v230.md)，仅使用合法已存端点/基点JSON和成本源码，实际算术在固定158执行。**新组合相对单Acc的全306成本为41DOWN、42UP、101非零UNRES、122EXACT，30cos为18升12降，弱支配Hfalse。** 基点对比计数130/32优于129/33并不意味着逐项更优。

## 身份、完整代价与收益

两次原始基点JSON逐字节相同，原9标量/clean/input/target/context/sem/t.25及E/表达负控制一致。原G相对半径均1e-5，请求.002073672602416671；实际acc .0020736772747721364、combo .002073677208553904，均在原2%门内但不完全相等。比较的是添加S并重新归一化的规则，不是纯S单独隔离干预。

对所有306键逐一比较combo−acc，guard固定1e-5+1e-4|原共同基点成本|，不改用候选成本。Float与80Decimal有向差及exactFraction包含通过，Decimal负门copy_negate避免默认精度截断；成本三函数AST与原来源精确。5个有理/角色例包含改善、退化、相等及±严格分辨边界。此区间只认证保存标量的差值运算，不是物理FK、网络或AD误差界。

全306：41改善、42退化、101非零未分辨、122不变；raw87降97升。全30cos18升12降，包含暖左all34与prefix_crossing D1–D3、暖右若干all/free/crossing高阶方向。窗重叠不独立，cos不是自然度或语音协调证据。42UP涉及暖acc/jerk/vel/tail、暖左右多阶幅度/向量残差和若干pose；完整列表与每键证书均保留。

| 冷左指标 | 单Acc端点 | 组合端点 | 关系 |
| --- | --- | --- | --- |
| S=跨度max/RMS−GT比率 | .24200943834809507 | .21859845873693784 | 下降，超原S门 |
| 跨度RMS绝对误差cm | .287169527175243 | .2840415821442357 | 改善，但仍较基点.28367759039558127差 |
| 跨度max绝对误差cm | .048203821311552986 | .004246774148631616 | 改善，OVER跨至UNDER |
| free世界向量D2 C | 2.918509819949501 | 2.914692296047591 | 超原门改善 |

S用原SciPy保存world raw重建，三状态两lane/exactFraction证书齐全；基点/组合与已保存TorchS在原1e-8 parity内。其combo−acc区间约[−.023410979611158626,−.023410979611155843]，不能与Torch已存值逐位混作同一源。RMS的两端都UNDER，max组合跨GT；形状比率改善并不保证绝对幅度全面恢复。暖右free世界D2残差由4.87250863493984升至4.873501286686006，差约.000992651746165585超原门.00052416985549136，是明确的成对取舍例，虽然两者都比原基点5.1416985549136小。

## 因果解释范围与剩余未知

减少的不确定性是：新增形状修正是否只带来收益、是否可凭基点退化项少一项来推完整弱支配。答案是否定的。固定输入/目标和同基点控制排除了这些变化作为差异来源，结果属于该加入S并归一化的规则；归一化改变Acc系数，实际FP32半径有微差，没有纯S隔离或唯一历史原因证明。

旧combo基点130DOWN32UP22UNRES122EXACT/raw42UP/cos2降、旧acc129DOWN33UP22UNRES122EXACT/raw42UP/cos2降全部保留，两固定候选均关闭，不调λ/半径重跑。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNGflags UNKNOWN、I/AT负结果/v5和旧STOP未知计数保持。新结果不授权训练或默认推理改变。

[全306成对证书](../../logs/c010_combo_acc_pair_JSON_CPU_20261111_v1/readback/paired_cost_rows.json)、[全30cos](../../logs/c010_combo_acc_pair_JSON_CPU_20261111_v1/readback/paired_cosine_rows.json)、[S及跨度GT侧](../../logs/c010_combo_acc_pair_JSON_CPU_20261111_v1/readback/paired_shape_spans.json)、[结果](../../logs/c010_combo_acc_pair_JSON_CPU_20261111_v1/readback/result.json)。

## 全部成本与恢复

0模型/数组/数值模块/AD/FK/FD/solver/候选/训练；306成本证书、30cos读出、3S重建、5有理角色例、2层身份控制。四审查/24source11dependency8gate负fixture。新CPU30whole24worker6exitsoft20forecast8，实际whole4.891/worker2.516/退出1.250秒。源准备/审查wall169.171秒含pin/noactive1.625秒不重复相加，传输/preflight2.312秒另计；后续本机协调发布未全计时且非零，无本机科学内核。

输入527023B，15输出339585B。RSSpeak/final30208000B；worker family18847039696/外部18846236355B分列。原CPU1/RSS256MiB/input2output2单1MiB/family32GiB/freeRAM16/disk48GiB保持。PythonRNG未变、无数值模块、最终资源PASS、typed恢复后一次发布/native双0/noalive15SHA，7604旧绑定保留。保留数据/权重/SHA/STOP/claim，无Git提交推送。[范围](../../logs/c010_combo_acc_pair_complete_JSON_20261111_v1/paired_combo_acc_scope.json)、[账本](../../logs/c010_combo_acc_pair_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_combo_acc_pair_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步

`COLD_SHAPE_TO_WARM_ACC_LOCAL_COUPLING_ZERO_UPDATE`：成对暖acc等退化引出新的可证伪机制问题：冷左S的下降是否在原基点直接抬高暖Acc，还是归一化/有限效应导致相对单Acc的取舍？首次测暖单层W=loss_acc_rec梯度，检验S·W严格负；A·W及W·W作为完整投影上下文，A/S重算作旧SHA精确控制。若S·W非负，直接不利符号机制被反驳，归一化/有限因素继续未知。

只需3GprivateVJP、3dot、2native2full9/SciPy2Torch2，0参数状态、候选或旧FD重跑；S公式AST/AA身份/旧资格和原parity保持。新180whole150worker15exit/原模型资源，完整实现、受影响资格、实际测量、恢复退出在同一单元完成；当前未发预算未启动，无余额继承，两个固定候选继续关闭。[完整唯一下一单元](../../logs/c010_combo_acc_pair_complete_JSON_20261111_v1/next_single_unit.json)。
