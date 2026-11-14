# C-010 结果与讨论 v195

2026-11-10；承接[v194](2026-11-10-c010-results-discussion-draft-v194.md)。**同一物理cotangent、原FP32输出接口及明确舍入条件下，两种affine反传的差异有逐坐标/L2界：相对主项系数α约1.78814×10⁻⁷，另有不可删除的σ缩放与坐标数下溢绝对项。** 这不是实际项目梯度误差上限，也未排除前向引起的物理梯度变化、模型Jacobian放大或其它AD算术。

## 因果对象与条件

沿用v194原始PyTorch cast反向回输入dtype的来源审查。令σ是原FP32表示值、j为**同一个固定物理cotangent**，精确实数a=σj。比较`P32=R32(σR32(j))`与`P64→32=R32(R64(σj))`；两者最终都回原生FP32模型输出接口，而不是比较另设FP64叶。

自行采用条件`|Rq(z)−z|≤uq|z|+ηq`，u32=2⁻²⁴、u64=2⁻⁵³、η32=2⁻¹⁴⁹、η64=2⁻¹⁰⁷⁴；要求各中间值无溢出、相应dtype取整、渐进下溢且无FTZ。σ精确表示、j固定、原mask精确布尔并在已知prefix清零。**这些不是实际项目flags/梯度/库内核的新增测量。** j在不同精度前向下相同，也没有被假定为实际事实。

## 自包含误差引理

令e0=R32(j)−j。`P32−a=σe0+e1`，其中`|e0|≤u32|j|+η32`、`|e1|≤u32|a+σe0|+η32`，所以：

`E32≤(2u32+u32²)|a|+(1+u32)η32|σ|+η32`。

FP64乘积t=a+e2后再转回FP32，`|e2|≤u64|a|+η64`，因此：

`E64→32≤(u32+u64+u32u64)|a|+(1+u32)η64+η32`。

三角不等式给同j逐坐标界`|P32−P64→32|≤α|σj|+β|σ|+γ`，其中：

`α=3u32+u32²+(1+u32)u64`，`β=(1+u32)η32`，`γ=2η32+(1+u32)η64`。

对mask m及自由坐标数n，已知前缀反传为0；用非负逐项majorant和L2三角不等式：

`||m(P32−P64→32)||₂≤α||mσj||₂+β||mσ||₂+γ√n`。

若j32≠j64，则必须保留`||mσ(j32−j64)||₂`，再分别加α32/α64对应的`||mσj32||₂`/`||mσj64||₂`及相同绝对项。该式没有消去前向几何导致的物理adjoint变化。即使取得cotangent上界，传播至固定精确模型Jacobian仍需`||J||₂`；实际参数反向算术还需额外界，当前均未知。

## 远端Float/80位Decimal证书

| 系数 | Float向外包络 |
|---|---|
| α32 | [1.1920929310349488e−7,1.1920929310349498e−7] |
| α64→32 | [5.96046448864129e−8,5.960464488641297e−8] |
| α | [1.7881393798990775e−7,1.78813937989908e−7] |
| β | [1.4012985478487136e−45,1.401298547848715e−45] |
| γ | [2.8025969286496335e−45,2.8025969286496354e−45] |

10个系数/常量都有独立80位有向Decimal记录，均被Float包络覆盖。`(1+u32)η64`单列：Float包络[0,1e−323]、Decimal严格为正；下界0是向外舍入的合法包络，不表示该项真实为0。源推导与最终式保留η64，不以数值量级小为由丢项。

**α仅是相对主项系数，不能独自称完整相对误差。** 只有`||mσj||₂>0`才可除以该范数，并仍须除入β、γ绝对项；接近零时比值可能无统一上界。σ/j/n及其范数均未读取，不能将系数当作实际项目误差或否证其原梯度问题。没有新的动作质量收益，旧候选保持关闭。

本轮减少的是“回到原FP32接口后纯反向舍入该怎样界定”的方法歧义。实际前向精度改变j的大小、模型/FK非线性及原有限收益短缺来源仍未知；不能用本界称曲率主因、选lambda或加训。

## 全部代价与收束

固定.158主机/账户/指纹，新的30whole/15worker/15exit，soft12留3，CPU1/RSS256MiB/input4MiB/output总单1MiB/family32GiB/freeRAM16disk48/prep180分计。3源hash审查/6gate/7角色负fixture先通过；另4个metadata成功真值对照拒绝native1或缺result的rawCOMPLETE。worker自身源码允许读，先保留原始错误再尝试格式化，COMPLETE必须有result；这些是本独立stdlib证明单元的守门，旧失败worker未修复或重跑。

v1未激活保留；激活前识别Float在正min-subnormal量级的向外下界可为0，v2仅调整包络资格为Float非负、Decimal严格正及完整包含，不在本机运行数值核。v2一次完成，whole **3.282秒**、worker **0.984秒**、退出回读 **1.157秒**、准备传输 **2.593秒**分别计。输入2个JSON共6439bytes，RSS peak/final23740416/23740416，worker/external family峰18846280692/18846243927bytes分列；completion前输出20301、全部回读21019bytes。本机协调/实现/推导/审查/发布未全计时非零，旧3小时不carry。

当前Python RNG未变、没有Torch/NumPy/SciPy模块，资源PASS/native双0/无强杀/noalive/输出SHA。0模型/数组/AD/FK/FD/候选/优化/训练持久更新。当前stdlib状态不能回填v194 Torch/NumPy RNG/flags/CUDA、v188或原neural未知。5374条继承绑定逐字保留，全部旧数据/权重/SHA/STOP/claim/未知计数及I/AT、讨论v5、收益退化/关闭路线不变。自然度NOT_MEASURED、协调NOT_ESTABLISHED；无活跃worker/队列/预算余额，不改默认/Git/用户变更或其它主机。

## 唯一下一步

`D2_RMS_EXACT_PHYSICAL_NORM_REMAINDER_AND_MODEL_CHORD_TANGENT_DECOMPOSITION_OR_CLOSE`：停止继续泛化精度结论，转D2/RMS本身的**精确几何余项与模型/FK弦切偏差分解**。在v=Dp/√12、r=||v||下，将Δv拆成径向a与正交b；正分母时norm弦余项`R=||b||²/(r1+r0+a)≥0`。再把参数一阶余项拆为这个metric弦余项、物理梯度点乘“模型/FK弦−参数切向”及算术项，后两者未知。

只用已发表v189 rawRMS/目标/实际FP32一阶区间等合法标量，不读动作数组、不重跑关闭候选。明确标记反事实条件：**仅若参数一阶恰等于物理弦径向项**，计算解释该短缺所必需的正交D2范数、正分母与OVER弦路径条件，Float80Decimal资格；不据此认定metric-only实际原因或曲率分摊。一项完整stdlib证明/证书，另冻<=30whole15worker15exit及原资源/准备分计，0Torch模型数组AD候选训练，本轮不发下一预算。

证据：[条件引理](../../logs/c010_pullback_interface_bound_CPU_20261110_v2/readback/scalar_certificate.json)、[自包含推导](../../logs/c010_pullback_interface_bound_CPU_20261110_v2/proof.json)、[完整结果](../../logs/c010_pullback_interface_bound_CPU_20261110_v2/readback/result.json)、[状态](../../logs/c010_pullback_interface_bound_CPU_20261110_v2/readback/state_restoration.json)、[全部代价](../../logs/c010_pullback_interface_bound_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_pullback_interface_bound_complete_JSON_20261110_v1/final_state.json)。
