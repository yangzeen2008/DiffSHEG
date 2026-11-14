# R-2026-10-14-005：单个真实速度场的精度与回传加性

关联 **E-273 / D-223**，承接[E272精确差量回传](2026-10-14-real-rk4-exact-seed-delta-pullback.md)。两个独立本机GPU worker使用同一真实E9网络、原Scott冷RK4首速度场输入值和原/新/精确delta三个seed，分别执行float32及float64参数回传。每worker5次真实网络调用/3参数VJP，合计10调用/6VJP。float32非加性残差L2约0.110420；float64约5.37157e-10，减少约2.056亿倍。42数组/1104参数指标行/8832固定原值复核通过，资源关闭、更新0。**仅是单速度场精度证据，不是完整RK4准入或数学精确oracle**；原四窗0/2、训练NO_GO、quality NOT_EVALUATED。

## 同一真实点与dtype支持

原E161银行source0/window0、seed144123、Scott外部speaker2/银行零基1、真实mel/HuBERT与原PE保持。按照原`sample_with_inpaint`冷首速度场配方，先CUDA float32生成1×34×192初始噪声，再生成已知区域固定噪声；全false mask不改变初始点，t=1、模型timesteps=1000。两个worker固定以float32生成这些源值，再按所需dtype无损cast；**本轮未运行完整采样器或50步求解**。

真实模型全部552参数分别为float32或float64。后者由原E9值无损转换，实际float64完整状态hash为`96b4d5740f0ac7faf6aca0e417e35242afe0317cd6d8de13291cb76dbaf88463`，前后一致；按原dtype回读的源值hash仍是原encoder `47bc45d1…200be5`。实际dtype原始状态和源值双重检查，不能用float32回读掩盖float64小幅更新。

生产`timestep_embedding`固定生成float32无梯度常量，直接`.double()`会有Linear dtype边界。执行器只在真实`time_embed`、`encoder_exp.time_embed`、`encoder_ges.time_embed`入口，把这些常量cast到真实权重dtype；每次检查无梯度、原float32 dtype、cast回读原值和5次调用的完整特征一致。float32支线同样经过该入口检查并保持原值/类型，真实网络/Linear/所有公式均执行，未替代模块或编辑生产代码。

位置编码由原buffer值cast，源mask仍依生产代码生成0/1，时间特征保留原float32计算值。故float64支线是**真实参数和支持网络算术的高精度对照**，不是所有操作重新推导的全float64数学模型。固定时间特征无需参数梯度，其cast不重写原公式。

两个worker均有普通无梯度输出与非重入checkpoint输出逐位相同；随后在同一个图上对首30帧全部192通道执行原seed、新seed、精确delta的3次VJP。精确delta在两种dtype中都无损。每worker普通1+checkpoint初始1+3完整重算=5次，三个真实分支子模块及时间特征同数。

## 加性残差随精度显著减少

| 指标 | float32真实网络 | float64真实网络 |
|---|---:|---:|
| 直接Gδ的L2 | 3.138006075e-5 | 3.138006044e-5 |
| 两大梯度G1−G0的L2 | 0.1104208911 | 3.138006018e-5 |
| 非加性残差L2 | 0.1104204467 | 5.371572248e-10 |
| 最大残差绝对值 | 0.003905793890 | 1.335353944e-11 |
| Gδ/大梯度差的余弦 | 0.01430274791 | 0.999999999854 |
| 描述性超差坐标 / 张量 | 35,452,339 / 538 | 0 / 0 |
| 固定原始抽样超差 / 坐标数 | 1824 / 4416 | 0 / 4416 |

均包含552参数、156,042,224坐标，None拓扑不一致0。仍以1e-6/1e-4对本小差量对象作描述，未改原组合门。非加性残差L2之比为205,564,482；float64直接delta与大梯度之差在范数/方向上也一致。两种dtype的直接delta范数接近，未将这种接近单独当跨dtype全部参数正确的证明。

CPU逐值确认两种精度的9组源输入、3组真实时间特征、3组seed完全相同，dtype也相同；实际计算时float64支线无损转换。两种dtype的完整速度场输出最大差2.483027413e-6，内部中间值及雅可比允许随精度不同，**不要求跨dtype输出/梯度逐位一致，也不把两个雅可比视作同一个精确对象**。

在这个固定真实点、相同源值和固定特征下，提高参数/支持算术精度使非加性残差明显减小，支持实际舍入/累加精度是单场残差的主要因素。没有定位某个kernel，也没有证实完整四窗全部超差都由它造成；float64残差仍非0，未宣称取得数学精确导数。

## 原值复核、状态和预算

两个worker各导出21数组：源输入9、完整输出2、seed3、固定参数样本4、原时间特征3。每个连接参数预先取最多8个均匀索引，全部552参数共4416坐标；float32/float64总8832个原始梯度坐标逐值重算差分和误差，未按失败点选择。42数组、1104命名参数指标行、完整聚合与保存超差样例复核完成；全156M新参数图未导出，**作者审查仍不是独立逐值重算所有参数**。

预冻结owner360秒、每worker120秒、watchdog140秒、所属树RSS6GiB、CUDA allocator6GiB、输出32MiB。最大持久CPU图是两份float64参数图，共2,496,675,584字节，delta逐参数释放。原QPC/STOP/Job/RSS限制保持。

父耗时72.25秒；实际采样点前向/反向阶段float32合计1.304秒、3VJP0.415秒，float64合计1.439秒、3VJP0.502秒。加载、完整哈希、CPU收集/比较与退出占其余时间；短点固定顺序/独立worker含初始化开销，不能据此推断完整RK4或训练的dtype成本倍率。

所属树RSS峰值4,055,134,208字节；float32 CUDA allocated1,335,489,024、reserved1,367,343,104字节；float64 allocated2,599,232,512、reserved2,703,228,928字节。两dtype实际模型/缓冲区hash不变，原dtype回读encoder一致，模式/RNG恢复、`.grad`不累积、更新0。两个原Popen句柄物理关闭，Job空且关闭，CPU审查确认两个原worker均不在运行。作者自检，非独立审查。

## 后续仅扩展到同一真实单窗

下一项设计将已支持的float64边界带回**原34帧RK4/50单冷窗**，保持原sampler公式/50步/时间格点，仍3个固定seed与全部552参数。初始随机噪声和timegrid继续由原float32生产代码生成；只在真实速度模型入口无损cast浮点输入/条件，第一次噪声点与本轮源数组逐位核对，后续RK4状态自然提升为float64。保留固定时间特征的局部dtype边界并按实际timestep核对，不能把单点5次相同时间特征的检查误用到200个不同速度点。

需先核准保留图/两CPU图和实际call计数，预算提议worker240秒、owner360秒、树RSS/CUDA各6GiB、输出32MiB、1000真实调用/3VJP。当前只设计，未执行；不改变训练/默认精度或原gate。它仍是固定归档cotangent的单窗诊断，不是原完整四活动窗实时辅助目标。

原件：[冻结协议](../../logs/e273_single_real_field_precision_20261014/protocol_v1.json)、[真实终态](../../logs/e273_single_real_field_precision_20261014/actual_outcome_v1.json)、[CPU作者复核](../../logs/e273_single_real_field_precision_20261014/author_review_v1.json)、[真实RK4单窗高精度设计](../../logs/e273_single_real_field_precision_20261014/next_real_rk4_float64_delta_design_v1.json)。论文正文、默认RK4/50和原负结果保持。
