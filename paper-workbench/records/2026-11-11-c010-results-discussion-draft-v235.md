# C-010 结果与讨论 v235：固定暖响应保护方向的四项局部充分条件通过

2026-11-11，触发UTC2026-11-10T19:32:15.142Z。接续[v234](2026-11-11-c010-results-discussion-draft-v234.md)。**一个固定“半暖余量”的理想单位方向U，同时具有A/S下降、暖响应优于原单位A及正Cauchy C下降下界，Htrue。** 全部是现存表示梯度的标量证书，0模型/向量/候选，不是动作质量结果。

## 冻结构造与公式更正

V=A+λS沿用旧λ=.017539706719236。B=AW+λSW，cA=AW/(||A||||W||)，cT=(1+cA)/2，H=√(1−cT²)，P=V−(B/WW)W，U=cT·W/||W||+H·P/||P||。这是标准正交投影几何的单个固定假说，不是新定理、架构、最优解或系数搜索。只计算相关标量区间，没有从梯度数组构造U或选择实际实施系数。

启动前源码审查发现上一轮next合同把A·U展开中的A·V误写成AA，漏掉λAS。本轮已改为**AA+λAS**，并加入精确二维反例：正确展开等于直接有理向量点积，遗漏项的展开不相等。旧合同/旧SHA保留，修正收据绑定到本轮plan/四审查，0运行前完成；未在看到结果后修正或重试。[更正收据](../../logs/c010_warm_headroom_JSON_CPU_20261111_v1/formula_correction.json)。

## 实际标量证书

原A/S/W身份、旧λ、直接测得AC与CC元数据alias均绑定；没有用T−N替AC，也没有新测CS/CW。全74978237坐标Gprivate基一致。六个sqrt（A/W/P/H/C/距离）都以Float和80Decimal向外舍入，再用exactFraction平方核对上下界；Decimal sqrt后next_minus/next_plus，不假设sqrt服从有向模式。正确带符号Gram表达、精确负号、正分母、0<cA<cT<1及Pnorm>0均通过。

cA∈[.9925528023114406,.9925528684222285]，cT∈[.9962764011557201,.9962764342111144]，||P||∈[3.063501680960818,3.0635097749530558]。由P⊥W及H²=1−cT²，理想||U||=1、W·U=cT||W||，两项形式几何身份与六组有理/角色例通过。

| 局部量 | Float认证区间或保守表达式 |
| --- | --- |
| A·U | [18.87072266210266,18.870726667776974] |
| S·U | [4.03851682893226,4.038565294797598] |
| W·U−AW/||A|| | [.08169014532191807,.08169087187390292] |
| C单侧下界表达式 | [34.39339322600326,34.39430941307652] |

A·U正确公式是cT·AW/||W||+H·(AA+λAS−B·AW/WW)/||P||；S·U对应AS+λSS−B·SW/WW。暖余量等于(||W||−AW/||A||)/2>0。令d=||U−A/||A||||，由单位长度得到d²=2−2A·U/||A||；本轮d区间[.07751889516092952,.07752183929017907]。利用C·U≥AC/||A||−||C||d得到正下界。表中最后一行是**下界表达式自身的区间，不是实际C·U的双侧区间**；其上端不能当成C·U上界，充分界失败也不能判实际不可行。

[全部结果](../../logs/c010_warm_headroom_JSON_CPU_20261111_v1/readback/result.json)、[A/S/暖/C四项证书](../../logs/c010_warm_headroom_JSON_CPU_20261111_v1/readback/projection_04.json)、[几何及反例资格](../../logs/c010_warm_headroom_JSON_CPU_20261111_v1/readback/geometry_qualification.json)。

## 减少的不确定性与质量边界

v232–234已将直接S−暖Acc冲突和归一化稀释定位到同一基点。现在进一步排除“在这个固定标准投影构造下，保护暖响应必然消灭A/S/C局部下降条件”的命题；四个充分下界均正，为一个新的固定有限检验提供依据。它不突破原关闭空间的一般可行性结论，也不保证其他32/42项退化可修复。

实际FP64构造、量化位移的暖响应保护、有限Acc/S/C/W和全部306/30cos仍未知。姿态、幅度、表情、自然度、协调不能由四个投影推断。旧combo32UP42rawUP2cosDOWN、相对acc42UP12cosDOWN及所有I/AT/v5/闭候选/STOP未知保持；旧两候选不重新准入。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNGflags UNKNOWN不回填。

## 全部代价与恢复

6sqrt、4投影、2形式身份、6有理/角色；0模型/数组/数值模块/AD/FK/FD/solver/参数向量/候选/训练。四审查/27source11dependency8gate负fixture。新CPU30whole24worker6exitsoft20forecast8，实际whole3.266/worker0.938/独立退出1.204秒。源准备wall205.438秒含pin/noactive1.640秒不重复相加，传输/preflight2.625秒另计，后续本机协调发布未全计时且非零，无本机科学内核。

输入39786B，22输出29137B。RSS采样peak24301568/final24084480B，worker family18846334982/外部18846247012B分列；原CPU1/RSS256MiB/input2output2单1MiB/family32GiB/freeRAM16/disk48GiB守门保持。PythonRNG未变、无数值模块/最终资源PASS/typed恢复一次发布/native双0/noalive22SHA，7890旧绑定保持。数据/权重/SHA/STOP/claim及用户改动保留，无Git提交推送。[范围](../../logs/c010_warm_headroom_complete_JSON_20261111_v1/warm_headroom_sufficient_scope.json)、[账本](../../logs/c010_warm_headroom_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_warm_headroom_complete_JSON_20261111_v1/final_state.json)。

## 唯一下一步

`FIXED_HALF_WARM_HEADROOM_DIRECTION_ACTUAL_FP32_FINITE_COMPLETE306`：用同一旧λ和原G相对半径1e-5，实际构造一次±保护方向，先以一般64×32实际位移·W证书检验暖保护（−方向比旧Acc−的已测投影多保留至少半个理想暖余量；+投影正），通过才做有限前向。A/S/W旧SHA精确控制，标量落在本轮证书域内，实际U64 norm距1≤1e-6，不作最后修正或归一化；实际FP32半径保持原2%门。

6native6full9/3VJP/FK8Torch8/2状态2恢复、2实际差阵资格及2新Wdot，完整306/30cos和全部退化逐臂保存。有限H还要求−Acc/S/C对基点下降、+上升，−暖Acc超原门优于旧单Acc−，+暖Acc对基点上升；完整成本或cos退化仍禁止联合质量宣称。0新C梯度/旧FD/训练/ODE，无系数半径扫描。新180whole150worker15exit/原模型资源，当前未发预算未启动，无余额继承；实现、受影响资格、实际完整有限试验和恢复退出在同一单元完成。[完整唯一下一单元](../../logs/c010_warm_headroom_complete_JSON_20261111_v1/next_single_unit.json)。
