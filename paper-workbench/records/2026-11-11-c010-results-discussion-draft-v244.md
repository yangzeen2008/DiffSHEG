# C-010 结果与讨论 v244：冷段形状代价具有不利的一阶贡献

2026-11-11，触发UTC2026-11-10T21:15:16.767Z。接续[v243](2026-11-11-c010-results-discussion-draft-v243.md)。**FIRST 直接实际FP32位移差 (U2−−U1−)·S 的Float区间[.00257530481838236,.0025753050934793705]严格正，Htrue。** 冷段形状退化已含不利一阶贡献；这不是联合质量、主导比例或单项Cw保护的隔离因果结论。

## 原始控制与新测量

原E9/modelSHA/t=.25、cold0/warmGT20的完整基点packet/9标量/306成本精确；A/S/W/Cw四梯度SHA/norm/None精确。S原物理资格和Cw缓存图沿用既有元数据与原函数AST，没有重放物理AD/FD。U2全部标量/实际norm/完整元数据与v242一致；U1向量公式AST与v236相同，标量/实际norm/旧λ半径精确，无最终修正或扫描。

两个已关闭负步仅作虚拟控制，均不安装、不前向：U1 deltaSHA `8acd425b8625642cc19c1917305aa90fd66ede17a2a79598c827dac894c0d229`、norm .0020736769381763318；U2 deltaSHA `3d7e5e07406b0e6aa872047dcbce8707fcc4f31d7b737351a44e2c85233df2a6`、norm .002073676614423187。两者原2%门通过但实际半径不精确相同，变化坐标数亦精确复核。两源差和直接pair差各74978237坐标均通过精确FP32源差资格，0例外Fraction坐标；3dtype组和1一般乘法参考通过。

唯一新增完整点积是直接pair差与S，不以两个已舍入点积相减代替。一般64×32证书包含乘法舍入及3N归约，ops224935251，Float区间包住独立80Decimal；只约束表示梯度的实数点积，不是完整网络AD误差界。[直接点积](../../logs/c010_U2_U1_SHAPE_pair_CPU_20261111_v1/readback/dot_PAIR_SHAPE.json)。

## 有限变化与因果范围

旧TorchS .22996944086109816，新TorchS .23255955898117375，保存有限差 .0025901181200755907，超过原2.390429789105331e−5门。有限差减直接投影为[.000014813026596219822,.000014813301693230968]，也严格正。[完整归因区间](../../logs/c010_U2_U1_SHAPE_pair_CPU_20261111_v1/readback/attribution_intervals.json)。世界跨度重建与Torch的既有≤1e−8一致性只用于身份控制，没有重新评价旧端点。

本轮减少的不确定性：**冷S成对退化是否只有有限步余项，答案是否定的；已存在不利的原基点一阶投影。** 余项仍混合有限非线性、浮点/后端和表示AD局限，不归因纯曲率，不报有限因果份额。配方整体和实际半径均有变化，不能隔离Cw保护项的独立效应，也不证明S代价在所有满足W/Cw保护的方向上不可避免。

完整v243负结果26DOWN59UP99非零UNRES122EXACT/raw123UP/cos15DOWN，冷RMS UNDER/max OVER及两跨度误差退化全部保留；暖Cw收益不抵消这些代价。自然度未测、协调未建立、旧neural最终RNG/flags未知与I/AT/v5基线保持。0新候选或质量准入。

## 全部代价、失败记录与退出

唯一一次worker：2native/2full9、4GprivateVJP、FK4/Torch4、2虚拟控制、3差阵、1一般dot、3dtype/1参考、0参数安装/候选前向/物理ADFD/训练/ODE。whole 21.609s、worker 18.266s、独立退出 1.265s；准备wall 161.331s含probe 1.625s，传输 4.656s另计。输入哈希1894554900字节，28输出/48246字节；RSS峰7907905536、最终7870672896字节，CUDA峰allocated 1109042688/reserved 1149239296字节，内外family分别记录。[账本](../../logs/c010_U2_U1_SHAPE_pair_complete_JSON_20261111_v1/all_cost_time_and_calls.json)。

4审查/43源码负例/49依赖负例/8门负例通过。前置审查两次元数据失败保留：AST同名unit误定位到一般dot标量、scalar限时别名用于native字段；只修审查定位/字段名，worker/plan/公式/资源未改，均在0次native前。旧源码与失败收据保留，无科学重试。全部参数/缓冲/requiresgrad/空grad/WeightNorm cache/钩子/平台缓存及Python/NumPy/CPU/CUDA RNG/flags恢复；typed恢复后发布，native双0/noalive28SHA、8626旧绑定保留。0默认推理改动/Git提交/旧预算继承，代码成功不算动作质量。

## 唯一下一步

`FIXED_W_AND_OLD_U1_S_IDEAL_CW_REACHABILITY_CERTIFICATE`：只用已存Gram区间，在固定W响应且S达到旧U1理想上界的平面上，认证单位球可达的最大Cw和A响应；检验S牺牲是该固定U2配方所致，还是这些响应约束的必需代价。固定3个目标常数、一个2×2Gram逆、一个sqrt组和完整域判据；0模型/数组/实际向量/候选/AD/FK，新固定158 stdlib30/24/6，未发预算未启动。成功只说明表示梯度理想几何的可行性，不保证冷C/有限或完整质量，也不重开U1/U2。[下一单元](../../logs/c010_U2_U1_SHAPE_pair_complete_JSON_20261111_v1/next_single_unit.json)。
