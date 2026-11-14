# C-010 结果与讨论 v193

2026-11-10，承接[v192](2026-11-10-c010-results-discussion-draft-v192.md)。**基点affine精度探针在首次原生前向之前STOP，未测得精度效应。** 独立源码审查定位唯一直接引用白名单遗漏；另外完成一个精确二进制中点反例，证明两臂梯度差同时含前向与反向精度作用，不能唯一分摊。本轮没有新动作质量收益。

## 运行证据与直接原因

固定192.168.50.158主机/账户/指纹，先过4份源SHA审查、8个gate与8个后端/精度角色负fixture。v1未激活：源审查发现NumPy目标哈希使用repr会漏全数组字节，保留v1另建v2，用dtype/shape/完整bytes SHA修正；这是激活前版本，不是科学重试。v2激活后不可变，不修复重跑。

worker加载模型/权重各1，feature4/label7数组，2随机张量；尚未开始native root即在`bound(P['reference_tangent_result'],True)`打开历史标量JSON时触发`Onlyboundinputs/runtime`。AST穷举22个字面`bound(P[key])`引用，与`inputs/private_bindings/sources`集合比较，**只有reference_tangent_result缺失**。它已在计划中有127850bytes/SHA绑定，仍未进入读白名单。拒绝发生在打开之前，本轮没有读取或重哈希该历史payload。直接源位置和实际traceback一致，是足够的STOP原因；不推测其它未执行阶段成功与否。

原4审查PASS只证明其实际覆盖条件；它们未检查这个依赖闭包，不能宣称完整准入通过。新独立metadata闭包检查会拒绝实际计划；仅在内存集合加入遗漏路径的正控制通过，再逐个删除22项均拒绝。未改旧源、未连接或启动新worker，不以这个正控制授权后续执行。该检查只覆盖字面引用，动态/嵌套读仍未知。

实际root/loss/FK/TorchFK/AD/outputVJP/306readout/参数拷入/恢复/新方向/优化/持久更新均0。没有result.json，precision value/gradient、306增减列表全部**UNKNOWN_NOT_MEASURED**；没有否证精度解释。旧候选继续关闭，v187的181 DOWN/0 resolved UP/3非零UNRES/122 EXACT及1个raw pose8增加保持。

## 独立可证伪的精度归因分析

原两臂在同一归一化输出上比较FP32 affine与FP64 affine，但梯度对照同时改变了两件事：物理坐标z，以及cast/mul反向算术。固定可微物理函数F，定义四格`g(i,j)=P_j(∇F(z_i))`，i为前向精度，j为pullback精度。

两对角差可沿两个路径精确拆分：`g(64,64)−g(32,32)=[g(64,64)−g(32,64)]+[g(32,64)−g(32,32)]`，也可经过另一交叉格。缺两个交叉格，就不能辨别其交互或唯一分摊前向/反向贡献。**总前向value干预若测得仍可解释；限制针对梯度组成归因，不否定整个读出对照。**

构造一个无模型、无新实测的精确反例：x=σ=1，μ=2⁻²⁴，F(z)=z²/2，binary32 ties-to-even，binary64 affine精确。这三个输入都可精确表示为binary32。FP32的`1+2⁻²⁴`正好是相邻数中点，取偶得到z32=1；z64=1+2⁻²⁴。

| 前向物理点 | FP32 pullback | FP64 pullback |
|---|---|---|
| z32=1 | 1 | 1 |
| z64=1+2⁻²⁴ | 1 | 1+2⁻²⁴ |

对角梯度差=2⁻²⁴；前向效应在FP32 pullback下为0、在FP64 pullback下为2⁻²⁴；交互恰为2⁻²⁴。value差精确为2⁻²⁴+2⁻⁴⁹。此为带明确取整/AD假设的符号构造，没有本机数值核或项目数组；不能把这些幅度或交互当作实际FM结论。字面舍入映射在非边界处局部常量，导数为0，边界可不可导；它与cast-backward identity的实现AD是不同对象。

本轮减少了“为什么准入STOP”和“两臂梯度差能否唯一归前向精度”的不确定性；实际FM段内抖动、幅度失配及旧候选有限余项的原因仍未唯一识别。没有自然度/协调或新质量证据，不能用梯度norm选lambda或加训。

## 完整代价与恢复

新180whole/150worker/15exit，原CPU4/RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32GiB/起始GPU10RAM16disk48/准备180秒上限。whole **9.218秒**，worker **6.375秒**，退出回读 **1.172秒**，准备传输 **3.907秒**分别计。准备未传数据输入；本机实现/审查/符号推导/发布未全计时，非零，旧3小时不carry。

输入SHA累计1894097694bytes；worker completion RSS peak 1547386880、finally RSS 1547374592、finally自报peak 1547374592bytes分列，不覆写。CUDA allocated/reserved 636295168/641728512；worker family 18846874242、external 18846240720bytes分列。completion前output1018、全部回读10814bytes。

原生worker/launcher均1，无强杀，创建身份无存活，7份回读SHA已核验。当前模型前后SHA相同，参数/buffer/requires_grad/全部grad None一致；Python/NumPy/CPU/CUDA RNG、flags、platform cache恢复，资源门PASS。当前恢复不回填v188或原neural最终RNG/flags未知。

5234条继承绑定逐字保留，全部旧数据/权重/SHA/STOP/claim和未知计数保留；I/AT/讨论v5、原关闭路线、所有收益与退化不变。自然度NOT_MEASURED、协调NOT_ESTABLISHED，无活跃worker、队列或预算余额。未改默认推理/用户变更/Git，未操作其它主机。

## 唯一下一步

`NO_MODEL_EXACT_MIDPOINT_FOUR_CELL_AFFINE_PRIMAL_PULLBACK_NATIVE_SCALAR_UNIT_OR_CLOSE`：在固定.158做一次**无模型、无数据数组、无随机数**的标量四格原生核验。只用上述1个精确中点，两个affine前向、至多2个物理scalar AD和4个affine VJP，发布全部值/dtype/梯度/交互/负控制。检验符号构造是否匹配实际后端；不读取被拒历史结果，不复跑旧基点worker，不造参数候选或读封存输出。完整实现/来源SHA/边界条件、原资源上限及另冻<=30whole15worker15exit/准备分计后一次完成，失败即封闭。本轮不发新预算；通路成功仍不是动作质量证据。

证据：[实际STOP](../../logs/c010_baseline_affine_precision_CPU_20261110_v2/readback/completion.json)、[当前恢复](../../logs/c010_baseline_affine_precision_CPU_20261110_v2/readback/state_restoration.json)、[闭包审查](../../logs/c010_baseline_affine_precision_STOP_complete_JSON_20261110_v1/source_dependency_closure_audit.json)、[符号四格](../../logs/c010_baseline_affine_precision_STOP_complete_JSON_20261110_v1/symbolic_four_cell_identifiability.json)、[全部代价](../../logs/c010_baseline_affine_precision_STOP_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_baseline_affine_precision_STOP_complete_JSON_20261110_v1/final_state.json)。
