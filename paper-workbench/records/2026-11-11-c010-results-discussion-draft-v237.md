# C-010 结果与讨论 v237：暖保护负步不支配旧Acc负步

2026-11-11，触发UTC2026-11-10T19:58:15.538Z。接续[v236](2026-11-11-c010-results-discussion-draft-v236.md)。**保护负步相对旧Acc负步：完整306为44DOWN、62UP、78非零UNRES、122EXACT；raw78降106升，cos13升17降，弱支配Hfalse。** 暖Acc和冷左形状/跨度收益伴随其它成本交换，不能由基点退化项数30vs33推断方案更优。

## 对照与数值边界

仅用已存合法JSON，0模型/数组/AD/FK/候选/端点重评分。原共同baseline字节相同；两stratum的输入、clean、target、噪声、前缀、语义、t=.25和E/表达负控制精确。实际半径沿用原2%门但微小不等，完整保护投影配方改变方向，不是隔离W项的因果干预。代码中历史局部键名`combo`本轮仅指v236的`protected_descent`，通过SHA绑定，绝非重读v230组合结果。

全部306使用原共同基点guard=1e-5+1e-4|baseline|，不以候选作新基点，不跨单位聚合。Float和80Decimal有向区间均包含exactFraction表示差；负guard使用精确copy_negate，严格边界5例和候选baseline角色负例1通过。UNRES非零保留，不升级为相等或改善。30cos同样完整保留，包括跨界窗口；重叠窗口不是独立样本。区间只约束已存标量表示差，不是物理FK/AD误差界。

## 收益与退化

暖Acc继续优于旧Acc步，冷左all34形状S由.24200943834809507降为.2299694408610944。冷左RMS绝对误差.2871695272→.2853563090cm、max绝对误差.0482038213→.0216966171cm均改善；但RMS仍UNDER、max仍OVER，原基点RMS误差.2836775904cm更小。形状收益不等于统一幅度修复。

62项可分辨成对退化包括cold原Acc/jerk/vel/tail、两侧world D2/D3及部分姿态，以及warm右free D2等。17项cos下降覆盖暖左free D1–D3、暖右free/all34 D1–D3及其它键；全键和全部原值在[完整成本表](../../logs/c010_protected_acc_pair_JSON_CPU_20261111_v1/readback/paired_cost_rows.json)与[cos表](../../logs/c010_protected_acc_pair_JSON_CPU_20261111_v1/readback/paired_cosine_rows.json)。没有以暖Acc改善抵消62项退化；E/表达精确不称新表达改善。自然度未测、协调未建立、历史neural最终RNG/flags未知保持。

本轮减少的关键不确定性是：**暖保护收益是否在完整成本上免费获得，答案是否定的。** 这建立了固定配方的实际交换表，但尚未区分暖右D2退化的一阶分量和有限余项，也不证明所有暖保护方向不可行。

## 全部代价与退出

306差/30cos/3形状重建/5有理guard/1baseline角色负例/2身份控制；唯一stdlib worker。whole 4.984s、worker 2.469s、独立退出 1.250s；源准备wall 63.234s含probe 1.609s，传输 2.703s另计。输入356715字节，15输出/341843字节；RSS采样峰29163520、最终29171712字节，内外family观测分别保留，完整见[账本](../../logs/c010_protected_acc_pair_complete_JSON_20261111_v1/all_cost_time_and_calls.json)。

PythonRNG未变、无数值模块、资源PASS、typed恢复后一次发布；native双0/noalive15SHA，8054旧绑定保留，0旧预算继承/默认推理改动/Git提交。成功通路不是质量证据。

## 唯一下一步

`WARM_RIGHT_FREE_D2_PAIRED_ACTUAL_DISPLACEMENT_FIRST_ORDER_ATTRIBUTION`：以原生共同基点的暖右free D2新梯度，测量“保护实际位移−旧Acc实际位移”的直接投影，检验成对退化是否已含严格正的一阶项；同时保存有限差减一阶项的余项，不归因纯曲率。旧两位移仅作为SHA精确的虚拟控制，不安装、不重跑旧有限前向；新物理目标固定AD/FD资格、4Gprivate+1physicalAD/3一般dot、2native2full9/0候选，固定158新180/150/15完整单元，未发预算未启动。[完整下一单元](../../logs/c010_protected_acc_pair_complete_JSON_20261111_v1/next_single_unit.json)。
