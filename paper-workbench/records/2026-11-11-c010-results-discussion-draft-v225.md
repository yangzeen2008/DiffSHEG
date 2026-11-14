# C-010 结果与讨论 v225：8辅助项投影已保存，零张量被误要求为None导致原执行STOP

2026-11-11（触发UTC2026-11-10T17:25:43.122）。接续[v224](2026-11-11-c010-results-discussion-draft-v224.md)。**新零更新执行已完成10Gprivate VJP、9dot与8个单项回执，随后在E零控制技术STOP/native双1，无原result/最终H/闭合诊断。原worker H保持UNKNOWN_NOT_SERIALIZED。** 独立已存回执支持“五个G相关项投影全严格正、三项E数值梯度全零”，不把该独立读出写回为原执行成功。

## 实际新测量与科学范围

原E9/config/模型全SHA、t=.25、cold34/warm14、YZ/sem/context/输入clean和两基点完整9项标量均精确校准。C与直接总A梯度SHA、L2范数及None列表分别精确匹配v217/v215控制：Cnorm308.81871224044914，Anorm88.69933559511709；未读取旧梯度数组。SciPy2/Torch2位置旋转<=1e-10及原C值校准通过，没有重做已完成的物理AD/FD资格。

新8项均按原.2/.8混合及原内含权重计算，对同一cold左手free_internal世界向量D2 RMS C的表示FP32 Gprivate梯度点积如下。Float区间均含独立80Decimal证书；这是梯度表示值的实点积包络，不是精确实网络AD误差界。

| 原辅助项 | 投影Float区间 | 读出 |
| --- | --- | --- |
| loss_vel_rec | [728.9298311198327, 728.9299100901537] | POSITIVE |
| loss_temporal_tail | [832.3987635647559, 832.3989502774159] | POSITIVE |
| loss_acc_rec | [1104.1146243934822, 1104.114730674512] | POSITIVE |
| loss_jerk_rec | [738.7456478596689, 738.745716905464] | POSITIVE |
| loss_expression_vel | [-1e-323, 1e-323] | EXACT_ZERO |
| loss_expression_acc | [-1e-323, 1e-323] | EXACT_ZERO |
| loss_expression_jerk | [-1e-323, 1e-323] | EXACT_ZERO |
| loss_x0_rec | [65.50267206034513, 65.50286842058952] | POSITIVE |

直接总A·C区间[3469.691665065576,3469.692138906324]严格正。五个G相关项全正，说明在这个冻结混合基点，总辅助项对C的有利投影没有掩盖这五项中的局部反向贡献；不意味着全部训练样本或全部成本相容。下行方向是−gAi，因此正投影只支持C的一阶下降，不保证有限参数步、姿态/幅度/表情/协调质量。原v217 N·C负/T·C正事实保留；组级v137或cosNT很高均不能替代本轮单项证据。

三项E的`exact_zero=true`、norm0、dot.value0，每项None_gradient_names为空；本次值来自实际返回张量的逐元素零检查，不是把None补零后假装实测。五项G的None列表也为空。8个component文件和9个dot均先落盘，后续失败没有抹掉证据。[独立已存读出](../../logs/c010_auxiliary_C_attribution_STOP_complete_JSON_20261111_v1/independent_saved_projection_evidence.json)绑定每条原始回执；它不重算梯度或补写原result。

## 失败机制与类型化终态

新科学worker将E零控制实现成“exact_zero且None项数=262”。实际每项E数值全零，但None项数=0，所以`E_AuxiliaryGprivateStructuralZeroControls`断言在全部测量后失败。这额外混淆了数值零与图未使用的表示属性，直接反例已保存。**不据None为空推断E对G存在非零反馈；不据值零强制要求None。** 原模型将G/E输出cat后交给整段张量及表情切片损失，源路径与沿图返回零张量相容；该解释限于绑定源码和本次实际回执，不冒充任意Autograd图定理。

原结果及单项和/直接A闭合诊断均未到达写入，保持MISSING，不在本机补算合计或重构原H。独立“五G正+E数值零”成立，与“E全部unused None”命题已被否定、原worker整体STOP是三个不同层次。官方v2.7.1 autograd源码URL已定位，但相关grad文档段提取超时，未作为结论证据；本轮依靠实际回执和绑定源。

已资格私有API首次接入实际科学worker的失败/资格/恢复/发布通路：独立函数globals只收不可变资格输入，成功结果需typed Envelope接收且全部恢复PASS后才能发布。实际异常被记录为SCIENTIFIC_EXCEPTION；恢复PASS、publisher未消费、result未发布，终态STOP/native双1正确保留。实际科学失败路径获得了本次观测支持，成功科学结果发布路径仍未测试，v224的8合成例资格不自动扩大为所有科学故障保证。[异常](../../logs/c010_auxiliary_C_attribution_CPU_20261111_v1/readback/exception_metadata.json)、[实际终态](../../logs/c010_auxiliary_C_attribution_CPU_20261111_v1/readback/terminal_lifecycle.json)。旧失败版本不修改不重跑。

## 收益、退化与完整代价

新180whole150worker15exitsoft120，实际whole17.532、worker14.250、独立退出1.250秒；准备传输4.157、初始pin/noactive1.609秒分列。本机工程/已存元数据/协调发布和文献尝试未全计时且非零，无本地科学数值内核或梯度数组读出。1模型/1checkpoint、2native2full9、10VJP/AD、9dot、8单项、SciPy2Torch2；0物理AD/FD/参数干预/候选/ODE/训练/持久更新。

输入1,894,056,585 B，23输出16,962 B。peakRSS3,084,083,200/final3,083,296,768 B，CUDAallocated1,110,804,992/reserved1,161,822,208 B；worker family18,846,865,008/外部18,846,249,875 B不同范围分别保留。原CPU4/RSS16GiB/CUDA10/11GiB/input8/output4单1MiB/family32/freeGPU10RAM16disk48/prep180上限保持。

参数/buffer/requires_grad/空grad/WeightNorm缓存/全模型SHA、Python/NumPy/CPU/CUDA RNG、flags、hooks/platform缓存恢复通过；native双1无强停、noalive23SHA。7176条历史绑定和所有旧I/AT/v5、完整306/cos收益退化、闭路线、STOP/claim/SHA/未知计数保持。自然度、协调及原neural最终RNGflags不回填，无默认推理/用户改动/旧权重数据变更，无Git提交推送。新的收益是单项归因和正确拒绝误发布；退化是整体执行STOP、缺失原H/闭合诊断以及仍无新有限质量证据。[成本账本](../../logs/c010_auxiliary_C_attribution_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_auxiliary_C_attribution_STOP_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步

`FIXED_SINGLE_ACC_EQUAL_RADIUS_SIGN_AND_FULLCOST_PROBE`：原weighted loss_acc_rec的实际C投影严格正，支持首次检验这一独立方向的有限符号传递；它不同于已关闭N/T/P/S固定方向，不是按raw dot大小声称最优。原相对G L2半径1e-5、实际FP32半径2%容差固定，单次构造−acc/+acc两临时状态；两基点共6native6full9/SciPy8Torch8，1个acc VJP作本次SHA控制，不重复全部8aux实验。目标H只检验−acc使C下降/+acc使C上升超过原guard；全306和30cos的每项raw/可分辨退化必须一并保留，任何可分辨UP禁止联合改善声明。

新单元采用数值零与None图元数据分开记录的正确角色，不修改或重跑v225来补原H；补受影响的零张量/None0元数据控制，保持类型化恢复/发布门。实施、受影响验证、有限试验、两次恢复和退出在同一新单元完成，不拆准备轮、不调半径、不加训。新180whole150worker15exit及原模型资源上限是待完整冻结的新边界，不继承本轮余额，当前未启动，详见[唯一下一单元](../../logs/c010_auxiliary_C_attribution_STOP_complete_JSON_20261111_v1/next_single_unit.json)。
