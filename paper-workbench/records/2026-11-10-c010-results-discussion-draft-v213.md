# C-010 结果与讨论 v213

2026-11-10；承接[v212 STOP](2026-11-10-c010-results-discussion-draft-v212.md)。**120行单状态误差水平全部分辨：96行幅度加权方向项D占比>1/2，24行幅度项A占比>1/2，0未分辨。每个状态24/6且六个例外键相同，否定“所有向量误差水平均由方向项占多数”的冻结假说。** 不是v212失败pair工作重跑，P−N变化主导性和实际失败参数仍UNKNOWN。

## 预注册问题与证书范围

`EXISTING_CERTIFIED120_VECTOR_ERROR_LEVEL_DIRECTION_SHARE_OR_CLOSE`。只读v212已发布120tuple的A/D/ε/guard区间及来源、原代数身份/STOP/scope与v211完整306/cos。**没有重新计算tuple、没有P−N/O−baseline差分、没有模型或新动作观测。**

固定A=(a−b)²，D=2ab−2cross，比例S=D/(A+D)，阈值严格1/2。A非负只来自已认证平方身份，可将区间下界与0交；实际120行均不需该交集修正（计数0）。D正、分母正在每个精度验证。Float向外和80Decimal向下/向上分别用输入证书盒求比值，不把同一量的来源区间与各lane自有包络表达式混为一谈，也不将新比值互含设为成败条件。

激活前冻结120行/4states/每state30，5精确有理fixture覆盖1/3、3/4、1/2、1、1/4，并用Fraction对两种比值区间作独立真值包含核验；1个精确包络角色反例证明两个合法下界表达式可以不同，不补造失败pair数据。source旧区间资格保持。判断D多数需要**两种精度下界都>1/2**，A多数需要两上界都<1/2，否则UNRESOLVED_OR_EQUAL；没有按预期删行或调阈值。

## 完整结果与异质性

| state | D占多数 | A占多数 | 未分辨/相等 | 所有30行S的Float外包范围 |
|---|---|---|---|---|
| baseline | 24 | 6 | 0 | [0.10072604307827214, 0.9878693978930069] |
| N | 24 | 6 | 0 | [0.10176100593500632, 0.9885242621179224] |
| P | 24 | 6 | 0 | [0.10136177720050706, 0.9878499069846794] |
| O | 24 | 6 | 0 | [0.10007888120412561, 0.9879082410751642] |

范围是30行整体的外包，不是某一行估计或独立样本的总体统计。全部120行数据、Decimal界、原单位/tuple/ε/guard均保存在[行证书](../../logs/c010_vector_levelshare_JSON_CPU_20261110_v1/readback/level_share_rows.json)。重叠scope及四个同源反事实状态不是120独立样本。

每个state的六个A多数键完全相同（cold的all34/free_internal重复scope也保留）：

- `no_prefix/LeftHand/all34/derivative3`
- `no_prefix/LeftHand/free_internal/derivative3`
- `GT20_std002/LeftHand/free_internal/derivative3`
- `GT20_std002/RightHand/prefix_crossing/derivative1`
- `GT20_std002/RightHand/prefix_crossing/derivative2`
- `GT20_std002/RightHand/prefix_crossing/derivative3`

即cold左手D3的两scope、warm左freeD3、warm右prefix-crossing D1–D3。其它24个每state键D多数。说明**方向罚项严格正不等于占多数**，不能用单一“方向错误”或“幅度错误”概括全部误差水平。相同分类在四个已保存状态稳定，不代表训练轨迹或其它样本稳定。

D是幅度加权的对齐罚项，理想向量关系下为2ab(1−cos)，其大小仍随a、b改变，**不是纯角度误差或解剖/神经因果**。S只针对A+D；实际保存MSE还含ε，原ε/guard完整保留。本轮没有将S称为真实神经kernel的MSE精确占比、自然度或协调分数。

本轮减少了“单点误差水平是否统一由D占多数”的不确定性，24个清晰反例否定普遍命题。它不能填回v212对P−N**变化**的30个主导性UNKNOWN；v212STOP、未捕获失败参数与0pair0control计数都不变。v210所有候选关闭、各自原baseline退化以及v211成对39DOWN141UP4UNRES122EXACT/raw40降144升/cos5升25降原样保留，无联合改善宣称。

## 全部成本与收束

仅固定.158/原账户/SSH指纹；启动前无研究Python。4审查、22源码变异/6依赖删除/8gate负fixture先过；与v212失败单元不同schema、输入、问题、输出和exclusive root，没有修订重跑旧worker。

新CPU30whole15worker15exitsoft12forecast8，CPU1/RSS256MiB/input2MiB/output2MiB单1MiB/family32GiB/freeRAM16disk48GiB/prep180分计。whole **3.812秒**、worker **1.531秒**、退出回读 **1.281秒**；准备传输 **2.750秒**、初始pin/probe **1.750秒**另列。本机工程协调发布未全计时非零，旧3小时/失败余额不carry，无下一预算。

实际source120/ratio120/5rational/1role/A交集0；新tuple/paired重构/model/checkpoint/数组/AD/FK/FD/solver/候选/端点/ODE/训练/持久更新均0，无NumPy/Torch。输入hash 508711bytes；completion前输出362486、全部11输出363706bytes。RSS峰/最终25092096/25092096bytes；worker/external family峰18847122077/18846579634bytes分列、两次family检查。

PythonRNG未变、无数值库/末次资源PASS，原生worker/launcher双0/noforce/noalive/11输出SHA回读。6430继承绑定与旧数据权重SHA/STOP/claim/所有未知计数保持；不改默认推理，不commit/push或操作其它服务器。当前CPU成功不算动作质量，原neural/v194/v188最终RNGflags、自然度协调及历史主因未知不补写。

## 唯一下一步：区分优化几何与统计目标

`PRIMARY_FLOW_MATCHING_WEIGHTED_CONDITIONAL_REGRESSION_TARGET_INVARIANCE_SCOPE_AUDIT`。新的可证伪假说是：在观测固定(t,xt,c)、目标无关且严格正的对角权重条件下，**无限容量条件MSE的最优回归目标是否不变，仅优化几何改变**。本轮没有核验或建立此定理；v209源各向异性、v210局部梯度变化、v213水平异质性都不自动回答这个统计问题。

一次完整单元：核验FM/conditional-FM原始论文的目标/定理与准确方程、URL，区分文献结论和自身推导；结合实际trainer/safety/prefix/flow/config，推导带权条件风险驻点条件，并用精确有理/多项式反例检验target-dependent权重、奇异掩码坐标不可识别、有限共享参数、完整9项辅助目标的边界。free坐标上的理想命题不能移植到已训练网络、known-prefix零权重、历史动力学或完整联合目标。不估计未知条件期望，不重开闭合候选或补v212pair。

本机只负责原始文献阅读/源码协调；科学代数检查仍仅.158，先冻结来源、完整反例/代码闭包和4审查，再一次新CPU30whole15worker15exitsoft12forecast8/CPU1RSS256MiBinput2output2单1MiB/family32/freeRAM16disk48/prep180分计，文献访问与时间另记。0model/数组ADFKFD/solver/候选/ODE/更新，失败STOP不重试。**本轮不启动、不发下一预算；尚未验证的目标不变性只是下一假说。**

证据：[完整结果](../../logs/c010_vector_levelshare_JSON_CPU_20261110_v1/readback/result.json)、[有理与角色资格](../../logs/c010_vector_levelshare_JSON_CPU_20261110_v1/readback/rational_role_qualification.json)、[全成本](../../logs/c010_vector_levelshare_JSON_complete_20261110_v1/all_cost_time_and_calls.json)、[范围](../../logs/c010_vector_levelshare_JSON_complete_20261110_v1/level_share_scope.json)、[下一单元](../../logs/c010_vector_levelshare_JSON_complete_20261110_v1/next_single_unit.json)、[完成入口](../../logs/c010_vector_levelshare_JSON_complete_20261110_v1/final_state.json)。
