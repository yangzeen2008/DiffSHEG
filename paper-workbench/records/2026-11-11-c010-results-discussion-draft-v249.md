# C-010 结果与讨论 v249：暖左D2对齐退化已有不利一阶贡献

2026-11-11，触发UTC2026-11-10T22:07:17.487Z。接续[v248](2026-11-11-c010-results-discussion-draft-v248.md)。**原基点新暖左free D2对齐损失 L=1−cos 与旧U3实际负位移的直接投影为 [.0008793924469965213,.0008793986162815935]，严格正/Htrue。** 这是表示梯度的一阶贡献存在证据，不是新动作质量或语音协调证据。

原E9/t=.25/cold0/warmGT20的9标量/完整306基点和四旧A/S/W/Cw梯度SHA/norm/None精确。新目标复用暖段AA/FK缓存：free 14帧，12个左手D2三维向量（m/s²），目标分离，正范数，Torch L与旧SciPy读数一致到1e−10。新物理AD固定最大绝对分量（flat4171/frame29/joint27/axis1），ε=1e−6rad中央FD两次；AD −7.903538347675278，FD −7.903538349118833，绝对差1.4435546091817741e−9，原OR容差通过。只资格一个坐标，未重放旧S/Cw物理AD/FD，不作全局AD误差界。[物理资格](../../logs/c010_warm_left_align_U3_CPU_20261111_v1/readback/alignment_physical_qualification.json)。

新Gprivate梯度norm112.62541407445714、None=[]、SHA `b1ba49dd3ac94264112eb0a41fc14b52751e6ced39ec73cd458a2344b9072bda`。旧U3配方元数据精确重建，仅一个虚拟FP32负状态，位移SHA `c993f219b8368f8cd9f0ca2f3e1d3e29689009066442a8983812385e27644a7f`、norm .00207367703384811、61444268变化坐标，均精确匹配旧记录。没有安装或端点前向。74978237源差坐标均精确、0例外，3dtype/1参考通过；唯一一般64×32点积含乘法舍入与3N归约（224935251 ops）。[实际点积](../../logs/c010_warm_left_align_U3_CPU_20261111_v1/readback/dot_U3_MINUS_ALIGN.json)。

已存有限余弦 .16453139780304388→.1625910183026997，L升约.001940379500344175；有限差减投影区间[.001060980884062581,.001060987053347654]也为正，仍混合有限非线性、后端和表示梯度局限，不称纯曲率或因果份额。[归因区间](../../logs/c010_warm_left_align_U3_CPU_20261111_v1/readback/alignment_attribution_intervals.json)。同一旧U3结果中，预测D2 RMS 2.4745230821→2.3269135231m/s²、仍高于目标.9552744608；向量残差RMS 2.5015913169→2.3673292665，同时余弦退化。因此残差和幅度读出变好不能替代对齐判据。**本轮排除了“该U3对齐退化只有有限余项”的解释；仍不能把它外推至D3、其它步或真实语音协调。**

旧完整41pairedUP/14cosDOWN、U3相对基点30UP/2cosDOWN、旧U2单独S投影未测、I/AT/v5负基线与自然度/协调/原neural RNGflags等未知均保持。未重新开放旧候选或训练准入。

一次worker，2native/2full9、5Gprivate+1physicalAD、FK4/Torch6（含2次新物理FD）、1虚拟状态/1差阵/1一般dot，0安装/候选前向/训练/ODE。whole 18.110s、worker 14.907s、独立退出 1.219s；源准备wall 180.863s含probe 1.609s，传输 4.906s另计。输入哈希1894637677字节，27输出/53196字节；RSS峰8056496128/最终6984794112字节，CUDA和内外family分列于[账本](../../logs/c010_warm_left_align_U3_complete_JSON_20261111_v1/all_cost_time_and_calls.json)。4审查/46源码负例/57依赖负例/8门负例；全状态RNGflags、参数/缓冲/空grad/cache/钩子/平台精确恢复，typed发布、native双0/noalive27SHA、9053旧绑定；无重试/余额继承/默认推理或Git改动。

唯一下一步 `SAVED_WARM_LEFT_D2_D3_MAGNITUDE_ALIGNMENT_ACCOUNTING_U1_U2_U3`：只用已存U1/U2/U3负步和共同基点，对固定暖左D2/D3六格做精确MSE幅度—对齐代数分解，检验幅度贡献是否抵消不利对齐项；保留读数闭合余差，不称因果份额，不跨单位聚合。8源行/6配对/5有理，0模型数组ADFK新点积，固定158新stdlib30/24/6，未发预算未启动。[下一单元](../../logs/c010_warm_left_align_U3_complete_JSON_20261111_v1/next_single_unit.json)。
