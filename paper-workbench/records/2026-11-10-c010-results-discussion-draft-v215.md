# C-010 结果与讨论 v215

2026-11-10；承接[v214](2026-11-10-c010-results-discussion-draft-v214.md)。**原固定混合基点的G-private主项与八辅助项聚合梯度内积严格为正，冻结“聚合辅助项与主项相抵”假说Hfalse。** N·A的Float区间[104504.40199636441,104504.40614472769]，cosNA约0.6141058；N与完整九项T的cos约0.99937116。只排除这个局部混合点的聚合冲突，不排除分层/单项抵消、真实数据其它状态或历史影响，更不宣称动作改善。

## 新问题、配对控制与严格身份

`NATIVE_FIXED_BASELINE_PRIMARY_AUX_FULL9_GPRIVATE_GRADIENT_CONFLICT_ZERO_UPDATE_AUDIT`。沿用原E9/config、dev0、34帧、t=.25、cold0/warm20、.2/.8、Y/Z/sem/person/context和模型whole SHA。仅两次native bridge、两次原full9；逐stratum全部九项标量、clean/X/target/mask/Y/Z/context/sem SHA均与合法原参考精确匹配。

N为原normalized primary，A为**原系数下8个辅助tensor的和**，T为原final_loss，完整评分配方未改。N/A/T各一次encoder_ges VJP（262张量/74,978,237坐标）；E/shared/其余参数只参与原前向而不做参数更新，全部param.grad仍None。N是这个**新完整梯度相互作用问题的必要配对控制**，不是重新测试旧N有限候选；其梯度SHA、范数和None列表均精确匹配v210公开元数据，未读取任何旧梯度payload或封存输出。

混合标量N=210.68931579589844、A=7.515607833862305、T=218.2049102783203，只作原损失图校准，不能从loss大小直接推梯度影响或质量。

| 梯度 | 表示值L2范数 | 梯度SHA |
|---|---|---|
| N | 1918.540707196648 | 13bfb5fce4926c627b27c1b5dfea0622040e044f48aaabb0f137202827907079 |
| A | 88.69933559511709 | 1d8dc4c25c4d1744326af78783dc3f2cd1f4520b36e5c7fda24f41a1aba1caa4 |
| T | 1974.2529863826699 | e22aae5a09314fd10dad30a5afdff85f90af479926c80a64d5522c828408ac94 |

## 全部内积、误差界与判决

以下界认证的是**实际存储FP32 VJP向量的实数内积**，不是实数神经网络导数误差。FP32乘积可在FP64中精确表示；在IEEE binary64近舍入归约、无溢出/下溢、加法次数≤2n+2block+16的条件下，用保守γ界及绝对乘积和上界包住归约误差。80位Decimal使用精确binary64 unit和分别向下的分母、向上的比值/误差，独立核验该标量界公式。它不反过来给FP32反传本身误差界。

| dot | FP64报告值 | Float向外区间 | 报告误差上界 |
|---|---|---|---|
| NN | 3680798.445170615 | [3680798.383890571, 3680798.5064506587] | 0.061280043523167876 |
| AA | 7867.572135015205 | [7867.572004031351, 7867.57226599906] | 0.0001309838531061015 |
| TT | 3897674.8542408906 | [3897674.7893501637, 3897674.9191316175] | 0.0648907263641184 |
| NA | 104504.40407054605 | [104504.40199636441, 104504.40614472769] | 0.0020741816212873463 |
| NT | 3785302.864369414 | [3785302.801348636, 3785302.9273901917] | 0.0630207773941591 |
| AT | 112371.97547409407 | [112371.97330269874, 112371.9776454894] | 0.0021713953196398797 |

N·A的80Decimal区间为['104504.40199636442891941346626644793313041191149486052465213084501514778773952829', '104504.40614472767149410269755954083640083808850513947534786915498485221226047171']，两种上/下界均远离0且为正，所以Hfalse，不用模糊的cos阈值判符号。cosNA Float [0.6141057899747332, 0.6141058347999939]；cosNT [0.9993711244396997, 0.9993711909925844]；cosAT [0.6417041230813857, 0.6417041692479636]。余弦界来自有界dot和有界正norm；若norm不可分辨会保留None，而不强行判方向。

对当前表示向量，−gN与−gA在各自梯度内积意义上不是局部相反方向。T接近N方向也不代表任何世界空间幅度/方向/姿态目标必然下降，原v210 N有限步的13明确退化和其它原306/cos结果一律不改。

独立三次VJP得到的gT−(gN+gA)用FP64测得L2 **0.0007729616674155851**、maxabs **1.1710450053215027e-05**。这是表示与反传算术闭合差的报告，不当作严格结合性、真梯度误差界或物理非线性原因。原native total的加法顺序保留，A聚合图也明确保留8tensor顺序。

本轮减少的是**“原混合基点上聚合八aux是否实际与primary相抵”**的不确定性：答案为否。v42/v214理论反例只表示可能，不代表这里已发生；正混合dot仍不能推出每个stratum或每个aux都同向，跨模式项和抵消仍未知。原v212缺失pair、自然度协调/泛化及原neural/v194/v188最终RNGflags未知不补写。

## 全部成本、状态与中断续接

仅固定.158/原账户/SSH指纹，初始无研究Python且GPU空闲15266MiB。4源码审查/24source变异/18依赖删除/8gate负fixture先过；native setup与原full9计算前缀AST精确。移除无用FK/registry/旧候选路径，不加载SciPy/旧gradientbank。原始checkpoint/features/labels原地使用，准备上传只含源码与小元数据。

新180whole150worker15exitsoft120forecast60，CPU4/RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32GiB/freeGPU10/RAM16/disk48GiB/prep180分计。whole **13.328秒**、worker **10.468秒**、退出回读 **1.203秒**；准备传输 **4.313秒**、初始pin/probe **1.859秒**另列。本机工程协调发布未全计时非零，旧3小时/失败余额不carry，无下一预算。

实际1model/1checkpoint、1feature包4数组/1label包7数组、2随机张量、2native/2原full9/2身份、3AD/VJP、6dot证书、74,978,237闭合坐标；全模型552参数张量/156,042,224坐标。参数安装/候选/optimizer/更新/FK/TorchFK/physicalFD/ODE均0。无新306/cos动作评估，旧全质量收益与退化原样继承，不把梯度通路成功当动作质量。

输入hash 1893782679bytes；completion前输出14445、全部11输出15936bytes。RSS峰/最终3418685440/3418685440bytes；CUDA allocated峰1110174208、reserved峰1166016512bytes。worker/external family峰18846569430/18846249246bytes分列，不混用不同采样scope。

全部参数/buffer/requiresgrad/emptygrad与模型SHA不变，WeightNorm派生缓存值未变、hook移除、platform cache身份及Python/NumPy/CPU/CUDA RNG和flags恢复，native worker/launcher双0/noforce/noalive/11输出SHA。stderr保留一次autograd cuBLAS初始上下文UserWarning，未删除或当作新故障，完整SHA/原生退出/恢复核验通过。

本轮后续heartbeat到达时研究已完成，继续同一发布单元，没有第二次启动；当前入口从同一运行状态CAS更新。contract中parent字段绑定的是前驱推导证书，另用parent_binding_annotation明确绑定前驱final_state，防止把两种角色混同。6546继承绑定、旧数据权重SHA/STOP/claim/所有未知计数保持；不改默认推理、无Git提交推送/其它服务器操作。

## 唯一下一步：原两模式的完整交互面板

`NATIVE_STRATIFIED_PRIMARY_AUX_GPRIVATE_SIGN_AND_CROSSMODE_AUDIT`。新可证伪假说：尽管混合N·A为正，cold/warm中至少一层N_i·A_i为负。混合正值含跨模式项，不能从现有三个混合梯度的摘要识别层内符号；两个精确有理混合反例将作为条件/归因控制，不能假装它们是真实数据。

同一原基点/两native/两full9，保留每层N和原8aux和，测**四个此前未测的分层Gprivate VJP**：Nc/Ac/Nw/Aw；不再测旧混合或T梯度。4norm+全2×2个N_i·A_j，共8dot证书，沿用表示FP32向量/FP64γ界/80Decimal标量核验。NNclean与全部9标量控制保持，旧混合正dot仅作为已知证据，不把分层梯度线性组合冒称精确原生混合AD或要求不可能的重结合SHA相等。

任一层内双精度上界负则Htrue；两层内均认证正才Hfalse；其余UNKNOWN。所有跨模式符号/范数保留，不删抵消项。0参数候选/FK/FD/ODE/训练，无新动作收益或历史归因；旧完整306/cos退化及v212等未知不改。4审查/闭包负fixture后一次新180whole150worker15exitsoft120forecast60/CPU4RSS16CUDA10/11input8output4单1family32/freeGPU10RAM16disk48/prep180分计，模型/RNGflags/cache/hooks/platform和双退出noaliveSHA完整；失败不可变STOP不重试，Hfalse不证明目标空间不可行。**本轮不启动新单元、不发下一预算，不重开旧固定候选或训练路线。**

证据：[原九项校准](../../logs/c010_primary_aux_gradient_CPU_20261110_v1/readback/baseline_objectives.json)、[3梯度元数据](../../logs/c010_primary_aux_gradient_CPU_20261110_v1/readback/gradient_metadata.json)、[6dot/余弦/闭合](../../logs/c010_primary_aux_gradient_CPU_20261110_v1/readback/gradient_interaction.json)、[恢复](../../logs/c010_primary_aux_gradient_CPU_20261110_v1/readback/state_restoration.json)、[全成本](../../logs/c010_primary_aux_gradient_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[下一单元](../../logs/c010_primary_aux_gradient_complete_JSON_20261110_v1/next_single_unit.json)、[完成入口](../../logs/c010_primary_aux_gradient_complete_JSON_20261110_v1/final_state.json)。
