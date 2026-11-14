# C-010 结果与讨论 v221：时间度量候选留下完整端点反例，原执行因终态变量污染STOP

2026-11-11；接续[v220](2026-11-10-c010-results-discussion-draft-v220.md)。**原worker为技术STOP，native双exit1，未产生result.json，原终态H保持UNKNOWN_NOT_SERIALIZED；不修改或重跑。** 两新参数端点、完整代价和恢复回执已保存。独立读取这些既存记录显示：S−两个核心误差均优于保存T−，但87项raw成本更高、2项cos更低，已直接反驳预注册弱支配。二者必须分开，不能把保存端点分析写成原worker成功。

本轮降低两项不确定性：这个固定非局部时间主项候选的局部收益不足以消除总代价转移；以及原执行STOP的充分直接原因是资格toy中的`error`标量覆盖了全局退出状态。不是整个时间度量家族失败、训练无效或历史FM根因证明。

## 冻结新机制与模型前资格

原FREE后缀n=34/14，B2为未乘dt的整数二阶差分，Mraw=I+B2ᵀB2/16，再除平均对角。源证明得到trace(L)=192/72、对称L=B2ᵀB2为半正定、绝对行和界16，故Mraw谱在[1,2]；平均对角分别23/17、37/28，归一化谱界[17/23,34/23]与[28/37,56/37]，条件数上界2。2个有理向量直接核验矩阵二次型与D2能量完全相等，无数值特征值阈值。

源码确认当前原始prefix mask/已知context经gesture_y送入字段的prefix_context_embed，当前有效帧固定全34，FREE后缀由该已知mask决定；原192/1000/按FREE帧归约和E分支不变。固定已观察诊断条件下的SPD风险恒等式及一个精确有理条件分布例通过。**完整训练valid mask可观察性/总体相容性仍UNKNOWN，有限网络容量/嵌入可逆性不假设；没有把v214对角隐藏S结论当非局部矩阵定理。**

在模型与权重加载前，2个实际Torch toy/6helper调用核验λ0精确加零回原张量、固定系数公式与有理真值在预注册守门内、改变E输入不影响G校正；未做toy AD，未把它们当动作质量。[源资格](../../logs/c010_temporal_metric_probe_CPU_20261111_v1/readback/metric_source_qualification.json)、[张量资格](../../logs/c010_temporal_metric_probe_CPU_20261111_v1/readback/metric_tensor_qualification.json)。原Z/桥/σ/条件/九项/默认推理不改，无λ或半径扫描。

## 保存的因果端点及所有代价

原E9/dev0/34/t=.25、cold0/warm20/.2/.8、YZsem/context/nativeclean/九项与306baseline精确控制；原T VJP norm1974.2529863826699、SHA与旧T精确一致。新S norm1556.6739216818899，SHA `26641d18ebd31c33a7e19159cf40543b9a5587127f96f89451a1665b94e3d5a1`；均None空。原相对G半径1e-5，请求.002073672602416671，两新S±独立从原基点计算，实际.00207367623689943/.002073676253047246，均及与保存T半径在2%内；不称精确等半径。

| 既存端点比较 | DOWN | UP | 非零UNRES | EXACT | raw升 | cos下降 |
|---|---:|---:|---:|---:|---:|---:|
| S− vs原baseline | 178 | 4 | 2 | 122 | 4 | 1 |
| S+ vs原baseline | 4 | 178 | 2 | 122 | 180 | 29 |
| S− vs保存T−（共同原B guard） | 72 | 55 | 57 | 122 | 87 | 2 |
| S+ vs保存T−（共同原B guard） | 4 | 180 | 0 | 122 | 180 | 29 |

S−的两个预注册核心确实优于T−：cold左free D2向量RMS从T的3.03103519915563至3.024762298298124 m/s²；cold左all34 max跨度绝对误差从.06816557628428388至.06655402078277106 cm，均为共同baseline守门下DOWN。但后者仍高于原baseline .04813888842225289；S−原baseline仍有cold左max all34/free重复、warm左free pair_RMS及warm pose41共4个成本UP。不能将4条当4独立样本，更不能以4比旧T的6少宣称联合改善。

S−相对保存T的2个cos下降是warm右prefix_crossing D1与D3；相对原baseline仍有warm右crossing D3下降。完整每状态47姿态、51表达/全局/导数、世界大小/向量、原九项及新主项/新总项、所有306与30cos、612保存T差证书/60cos均在[负向包](../../logs/c010_temporal_metric_probe_CPU_20261111_v1/readback/temporal_metric_descent.json)与[正向包](../../logs/c010_temporal_metric_probe_CPU_20261111_v1/readback/temporal_metric_ascent.json)。新原九项loss下降或两核心改善不抵销其它代价。

独立[端点证据提取](../../logs/c010_temporal_metric_probe_STOP_complete_JSON_20261111_v1/independent_partial_endpoint_evidence.json)仅复制既存JSON字段/列表与其计数，没有补写原result.json、重算模型/评分或把未序列化H升级成原运行已报告值。弱支配反证来自既存87rawUP/2cosDOWN，固定M/半径/支持在此关闭，不推其它时间度量不可行或准入训练。

## STOP的直接源证据与恢复

主模块初始化`error=None`。插入的toy顶层循环在worker第185行执行`error = abs(float(delta) - float(ref))`；最后一个warm toy差值为.0023625090325367637（小于其guard .25076537518759034），与completion中数值error逐位相同。原程序其后要求`result is not None and error is None`才写result，因此跳过；末尾`if error: raise RuntimeError(error)`产生原stderr同一数字与native exit1。

AST模块作用域审计列出7个error写入点并定位唯一toy普通流程写入；原STDERR只显示末端RuntimeError数字，无更早捕获异常字符串。它是足够直接的失败机制；不猜测没有证据的其它分支，也不将原4审查PASS当此角色已覆盖。[原STOP](../../logs/c010_temporal_metric_probe_CPU_20261111_v1/readback/completion.json)、[源审计](../../logs/c010_temporal_metric_probe_STOP_complete_JSON_20261111_v1/source_error_lifecycle_audit.json)。原worker、toy、SHA、claim、STOP全保留，绝不修复重跑当前单元。

两个参数状态都完成即时恢复；最终参数/buffer/gradflags/emptygrad、WeightNorm缓存、模型全SHA、当前Python/NumPy/CPU/CUDA RNGflags、hooks/platform均有成功回执。[每臂恢复](../../logs/c010_temporal_metric_probe_CPU_20261111_v1/readback/per_arm_restoration.json)、[末端恢复](../../logs/c010_temporal_metric_probe_CPU_20261111_v1/readback/state_restoration.json)。这些当前状态证据不回填原neural未知。独立原生句柄双exit1/无强停/noalive/16输出SHA读取，退出不是成功。

实际1模型/1checkpoint、6native6原九项+6新primary、2GprivateAD、FK8/Torch8、2状态2恢复、612pairedscalar60cos及模型前2integer1conditional/2toy6调用；0训练/永久更新/ODE/FD。新180whole150worker15exitsoft120forecast60，actualwhole16.422、worker13.266、退出1.313秒；准备与probe各自见[完整账本](../../logs/c010_temporal_metric_probe_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)，本机工程协调发布未全计时且非零。

原CPU4/RSS16GiB/CUDA10–11GiB/input8/output4单1MiB/family32GiB/freeGPU10/RAM16/disk48/prep180保持。RSS3,885,760,512 B、CUDA1,109,042,688/1,166,016,512 B，输入SHA1,894,322,846 B，16输出481,772 B；worker family18,847,437,662/外部18,846,714,860 B分范围保留。35源码角色/27闭包限额/8准入负例在唯一激活前通过，但未覆盖实际全局error污染。最初build因通用counts锚点多次命中在激活前停止，改为行首唯一锚点并逐字节核对已有准备文件，无科学重试。

6923条旧绑定、I/AT负结果/v5、所有旧闭路线/成本退化/STOP/claim/SHA/未知计数保留；本次新增worker终态H未知也保留。自然度、协调、历史根因/泛化、完整训练相容性与原neural最终RNGflags均未补齐；默认推理、用户改动、旧权重数据不改，无Git提交推送。

## 唯一下一步

`TERMINAL_ERROR_NAMESPACE_AND_TYPED_PUBLICATION_LIFECYCLE_QUALIFICATION`：在一个完整、可执行的私有协议单元内，将资格检查隔离到显式参数函数命名空间，使用类型化终态信封、恢复成功/结果存在/无失败/只发布一次的门；必须拒绝当前真实碰撞源，并保留所有失败记录。固定8个运行协议例覆盖成功、局部float不污染、资格异常、恢复失败、缺结果、数值错误状态、重复发布和篡改绑定回执；AST覆盖顶层控制流写入，函数局部error可允许，不宣称任意Python安全证明。

只验证受影响接口，0模型/数值模块/权重/AD/FK/候选/训练，旧worker不改不重跑。完整控制、30秒CPU/原资源、STOP/RNG/退出SHA见[下一单元](../../logs/c010_temporal_metric_probe_STOP_complete_JSON_20261111_v1/next_single_unit.json)。这次技术阻塞已有新直接信息，不重复失败动作；下一协议资格若失败记录反例关闭该版，未分配新模型或训练预算。
