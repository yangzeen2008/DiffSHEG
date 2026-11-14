# C-010 结果与讨论 v210

2026-11-10；承接[v209](2026-11-10-c010-results-discussion-draft-v209.md)。**相同实际参数半径下，仅改变primary的G通道权重就改变梯度方向（余弦0.371081902）；但物理AA等权primary的下降方向仍造成25项明确退化、33项raw上升和5项方向余弦下降，冻结联合改善假说被否定。** 新固定探针关闭，不调半径、不转为训练准入。

## 因果对照与资格

`NATIVE_NORMALIZED_VS_PHYSICAL_PRIMARY_GPRIVATE_MATCHED_RADIUS_FINITE306_CAUSAL_PROBE_OR_CLOSE`。固定原E9 checkpoint/config、dev0、34帧、原Y/Z/sem/person、t=.25、cold0/warm20及.2/.8混合。原normalized primary L_N不变，P只把全部141个G通道权重改为σ²/mean(σ²)，均值1；原E权重、192分母、mask1000和自由帧平均均不变。原完整9项评分并未换成P。

仅encoder_ges的262张量/74,978,237坐标有临时干预，E/shared/其余参数固定。各做一次基点VJP，N梯度范数1918.540707196648、P为2575.370262574477、均无None项。梯度余弦0.37108190204254343为正，因此不能说两个目标全局相反。

新半径规则r=1e−5×原G参数范数207.3672602416671，即0.002073672602416671。三臂均直接从原基点构造FP32值，实际norm依次0.002073677193566063、0.0020736755742722978、0.0020736755644352096；请求偏差约2.214e−6/1.433e−6/1.428e−6，臂间亦通过冻结2%资格。没有重缩放、剂量搜索或累积更新。实际deltaSHA、changed坐标、梯度dot均保存在[半径资格](../../logs/c010_primary_weight_probe_CPU_20261110_v1/readback/actual_radius_qualification.json)。

基点与三臂各两根native bridge、原9项/306代价/30cos均实际重算，目标FK每stratum缓存；E输出SHA、表情误差及表情时间项保持逐位相同，源输入/目标/上下文控制均过。10次SciPy和10次TorchFK的旋转/位置parity全部≤1e−10。新objective不复用旧封存gradientbank，也不重开W544、旧G、v203/v205固定提议。

## 收益与完整退化

五个warmRight目标都是原guard DOWN，然而N在这五项数值都低于P；**更大物理primary下降并未换来更好的这些world目标**。单位沿用原readout：pair误差cm，D2为原二阶运动幅度相对GT的绝对误差（m/s²）；D2幅度误差与另列world_vector残差指标不混同。

| 目标键 | 基点 | N下降 | P下降 | P反向 |
|---|---|---|---|---|
| GT20_std002/world/RightHand/all34/pair_RMS | 2.5170930046861777 | 2.434751640432145 | 2.475179761892605 | 2.5587527816361764 |
| GT20_std002/world/RightHand/all34/pair_max | 3.6537716079034404 | 3.564874748102966 | 3.6163627577327553 | 3.690371783160952 |
| GT20_std002/world/RightHand/free_internal/pair_RMS | 2.418548808339944 | 2.3673118565603612 | 2.4019828344614336 | 2.4351478558725717 |
| GT20_std002/world/RightHand/free_internal/pair_max | 3.264513478391347 | 3.1756166185908725 | 3.227104628220662 | 3.3011136536488586 |
| GT20_std002/world/RightHand/free_internal/derivative2 | 1.7227179600325528 | 1.7071877271737832 | 1.7087412121670602 | 1.737914687703881 |

所有306项与30方向余弦均完整保留（重叠窗口非独立样本）。DOWN/UP按原guard 1e−5+1e−4|基点|；raw无guard，UNRES是非零且未越guard。cos数量不是自然度或协调证据。

| 臂 | DOWN | UP | 非零UNRES | EXACT | raw降 | raw升 | cos升/降/exact/unknown |
|---|---|---|---|---|---|---|---|
| N下降 | 169 | 13 | 2 | 122 | 171 | 13 | 27/3/0/0 |
| P下降 | 140 | 25 | 19 | 122 | 151 | 33 | 25/5/0/0 |
| P反向 | 26 | 137 | 21 | 122 | 38 | 146 | 5/25/0/0 |

N退化主要包括cold左手pair_max与D1–D3、左手D2–D3向量及warm pose41；P包括cold左手幅度/D2–D3与若干姿态、warm左手free幅度、warm右手all34 D1及若干姿态。**任何rawUP已阻止联合非退化/模型质量宣称**，不能只选右手幅度或jerk。122EXACT对应held E指标。P反向具有相反的目标符号响应，也保留其全部收益与退化，不作为第二次搜索。

混合基点L_N=210.68931579589844、L_P=121.76861572265625、原full9=218.2049102783203；N下降后full9=214.1938934326172，P下降216.75634765625，P反向219.84780883789062。两下降臂均同时降低N/P，故不是“一个只能升、另一个只能降”。

| 臂 | 有限∆N | 有限∆P | gN·实际δ | gP·实际δ | N有符号余项 | P有符号余项 |
|---|---|---|---|---|---|---|
| N下降 | -3.89971923828125 | -1.9362640380859375 | -3.9784230618279683 | -1.9817535753490894 | 0.07870382354671834 | 0.04548953726315186 |
| P下降 | -1.3837738037109375 | -4.843360900878906 | -1.4763182672457276 | -5.340469385082559 | 0.09254446353479007 | 0.49710848420365306 |
| P反向 | 1.5686798095703125 | 5.836891174316406 | 1.4763182619360806 | 5.340469359752857 | 0.09236154763423188 | 0.49642181456354884 |

余项定义有限变化−基点梯度dot，包含非线性响应及FP32表示/算术等，不能全部归为曲率。P下降的物理primary下降更大，且其反向符号控制成立，支持**目标权重对这个固定局部更新方向与响应的因果作用**；不能识别历史训练中幅度/段内抖动的主因，也不能把AA坐标等权当作world运动或全代价等权。world几何、跨关节与prefix分层具体机制仍未知。

冻结H要求P下降的五目标DOWN，同时306rawUP0/resolvedUP0、cosDOWN0/UNKNOWN0、E/源控制过。五目标和控制过，但25UP/33rawUP/5cosDOWN直接否定H。关闭仅限本次固定probe；不推目标空间不可行，也不重开旧闭合路线。

## 全部成本与恢复退出

仅已授权.158固定主机/Administrator/原SSH指纹；启动前无研究Python。新180whole/150worker/15exit、soft120/forecast60；CPU4/RSS16GiB、CUDA allocated10/reserved11GiB、input8GiB、output4MiB单1MiB、family32GiB、freeGPU10/RAM16/disk48GiB、prep180另计。whole **19.187秒**、worker **16.203秒**、退出回读 **1.328秒**；准备传输 **3.906秒**、初始pin/probe **1.844秒**分列。输入checkpoint/features/labels原地使用未传输，准备包括代码上传/身份/只读SHA和资源检查。本机工程协调发布未全计时，不能当零；旧3小时余额未沿用，无下一预算。

实际计数完整见[成本账](../../logs/c010_primary_weight_probe_complete_JSON_20261110_v1/all_cost_time_and_calls.json)：1模型/1checkpoint、1feature包4数组/1label包7数组、2随机张量、8native bridge/8身份/8原full9/8替代primary、2AD/VJP、3临时FP32参数状态/3恢复、10FK+10TorchFK/8预测parity/120向量tuple；全模型552参数张量/156,042,224坐标，训练/持久更新/ODE/physicalFD均0。

输入hash 1894036749bytes；completion前输出513157、全部17输出514722bytes。RSS峰4317118464、最终4291837952bytes；CUDA allocated峰1109041664、reserved峰1166016512bytes。worker/external family峰18847177126/18846748032bytes分别保留，不以不同采样scope互相替代。

4绑定源审查/8gate/16source/19依赖删除负fixture均在激活前通过。审查开发时先发现generic finally会掩盖arm restore缺失，改用actual qualified arm内的evaluate→restore AST顺序；再修复同一行分号的lineno/col比较，不改worker、不启动额外科学重试。冻结worker头部留有旧rank脚手架描述，已在运行前[标签注释](../../logs/c010_primary_weight_probe_CPU_20261110_v1/scaffold_label_annotation.json)说明；有效schema/契约/源码/实际计数一致为2AD/8native/3状态，原SHA不改。

参数/buffer/requiresgrad/emptygrad、WeightNorm派生缓存值、Python/NumPy/CPU/CUDA RNG和flags、platform cache/hooks均恢复。WeightNorm缓存是值恢复，不宣称恢复旧autograd图。模型before/after SHA相同；native worker/launcher双0、无force、noalive、17输出SHA回读通过。原neural及v194/v188最终RNG/flags未知不被本轮成功补写。

6259继承绑定和旧证据/权重/SHA/STOP/claim/全部未知计数逐字保留；默认推理未改，无Git提交推送、无其它服务器。自然度/协调/泛化仍未证实，代码通路成功不作为动作质量证据。

## 唯一下一步

`EXISTING_V210_PAIRED_OBJECTIVE_TO_WORLD_RANK_REVERSAL_AND_PREFIX_STRATIFICATION_CERTIFICATE`：只在合法v210 JSON上新做**N对P成对排序与cold/warm分层证书**。冻结“P自身目标更好但五个warmRight目标均劣于N”的比较，检查该错序是否逐stratum成立，避免把.2/.8混合造成的排序归因给通道或几何；保留原full9/全306原guard与raw配对符号、全部30cos及raw/GT幅度under/over crossing。以保存的FP数作独立Float/Decimal向外界核验，不推未保存精度/kernel误差界或历史原因。

一完整CPU/JSON单元，0模型/checkpoint/数组/AD/FK/FD/solver/新候选/ODE/训练；4审查、全闭包负fixture后新30whole15worker15exit/soft12forecast8、CPU1/RSS256MiB/input2MiB/output2MiB单1MiB/family32/freeRAM16disk48/prep180分计，失败STOP不重试。下一轮先冻结，**本轮不启动、不发下一预算**。若within-stratum否定预期，原样记录并关闭该细化命题；不以分析结果重试本次固定探针。

证据：[完整原306/方向/有限响应](../../logs/c010_primary_weight_probe_CPU_20261110_v1/readback/result.json)、[状态恢复](../../logs/c010_primary_weight_probe_CPU_20261110_v1/readback/state_restoration.json)、[范围](../../logs/c010_primary_weight_probe_complete_JSON_20261110_v1/primary_weight_probe_scope.json)、[下一单元](../../logs/c010_primary_weight_probe_complete_JSON_20261110_v1/next_single_unit.json)、[完成入口](../../logs/c010_primary_weight_probe_complete_JSON_20261110_v1/final_state.json)。
