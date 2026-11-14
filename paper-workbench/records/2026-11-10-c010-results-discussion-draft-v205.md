# C-010 结果与讨论 v205

2026-11-10；承接[v204](2026-11-10-c010-results-discussion-draft-v204.md)。**固定前三自由帧的基点预测，只改变晚99个右345坐标：完整306没有逐值增加，原跨边界成本/向量与cos退化全部消失；但D2收益比严格半收益门槛少约1.21e−5，冻结假说仍为false，固定提议关闭。** 这是物理输出反事实证据，不是神经模型、自然度或协调改善。

## 因果对照与域

`BASELINE_FIRST3_FREE_AA_FIXED_RIGHT345_LATE99_COMPENSATION_SINGLE_FINITE_UNIT_OR_CLOSE`。沿用原checkpoint/config/YZ/sem/person/t=.25/cold0warm20、eval+grad-enabled和同一原生基点306；基点物理AA SHA `37e3e5dc91ced0af916ed6cab99855438fd791d1c1338bfa51b87d4a58e3f9c7`。原20帧GT前缀不变，帧20/21/22固定为**基点预测，非追加GT**。只有帧23..33×右345×三轴的99坐标可变，Spine/其它坐标固定。评分free_internal仍从20开始，**22/23接缝未移出指标**。

v204源图排除晚帧对crossing D1–D3的影响；本轮干预实际核验全部6项右crossing成本/向量、3项cos记录精确baseline。相对v203新域移除了前三自由坐标，但求解器也重新产生一个方向，**不是只消融v203相同晚分量的配对效应估计**。可支持时间支持约束能构成无该边界退化的输出见证，不能唯一分摊方向改变/冻结前三帧的收益或解释历史FM段内抖动。

保存的v203十行126维梯度逐字节SHA验证后去掉前27维，0新AD/FD；两crossing D1行精确零，改为结构保持而非不可能的严格下降。两max重复行只合并求解器代表取强门，原十行全部后验。其余八目标沿用原门：D2提议目标半v201收益+2guard，保护目标2guard；实际delta后验D2至少半旧收益+guard，其余非零目标至少guard。旧18FD只资格旧v201方向，**不是新方向全梯度误差证书**。

一次SLSQP零初始、非负、max64/ftol1e−12，实际7迭代/7nfev/7njev、0.078秒，无重启、裁剪或归一化。55Gram与10实际postdot双Float/80Decimal通过后评分一个端点；solver success不作最优或可行证书。实际AA L2 0.0007682770980602435rad≤原cap0.0008910662860328071，delta SHA `97c484549a45f51e3f46101963e2736605e1f6070e852a116b179f6f3a8c2f6d`，endpoint SHA `47623550b48d26d8dfe6aa7dc9c2b637ee4b06343e08886ffacf71afdb842946`。

## 十行与完整质量代价

| 原key（各用原单位） | 实际一阶区间 | baseline成本 | 端点成本 |
|---|---|---|---|
| GT20_std002/world/RightHand/free_internal/derivative2 | [-0.04692949570857353, -0.04692949570857258] | 1.7227179600325528 | 1.6761651317687751 |
| GT20_std002/world/RightHand/all34/pair_RMS | [-0.0037610312691749473, -0.0037610312691748675] | 2.5170930046861777 | 2.5133255599884183 |
| GT20_std002/world/RightHand/all34/pair_max | [-0.00938281179831286, -0.009382811798312646] | 3.6537716079034404 | 3.6443889843586206 |
| GT20_std002/world/RightHand/free_internal/pair_RMS | [-0.007184384722264078, -0.00718438472226397] | 2.418548808339944 | 2.4113496893624387 |
| GT20_std002/world/RightHand/free_internal/pair_max | [-0.00938281179831286, -0.009382811798312646] | 3.264513478391347 | 3.255130854846527 |
| GT20_std002/world/RightHand/all34/derivative1 | [-2.7733718070175017e-05, -2.7733718070171734e-05] | 0.038668590350676546 | 0.03863559209154793 |
| GT20_std002/world/RightHand/free_internal/derivative1 | [-4.678702128590081e-05, -4.6787021285895373e-05] | 0.07346511852035403 | 0.07340945051243453 |
| GT20_std002/world/RightHand/prefix_crossing/derivative1 | [0.0, 0.0] | 0.2997647622875358 | 0.2997647622875358 |
| GT20_std002/world_vector/RightHand/prefix_crossing/derivative1 | [0.0, 0.0] | 0.32905440097956495 | 0.32905440097956495 |
| GT20_std002/pose/3 | [-2.3593123812628724e-05, -2.3593123812628494e-05] | 0.017965619063139295 | 0.017942586853029695 |

八个非结构目标有限DOWN，两项结构边界目标精确。四个幅度误差（原UNDER）下降，两项D1原UNDER失配下降；这是向GT增幅而非只靠少动。姿态3误差下降。D2成本1.7227179600325528→1.6761651317687751m/s²，收益区间[0.046552828263777705, 0.04655282826377772]；v201收益[0.09312990423313393, 0.09312990423313396]。收益减半旧收益[-1.2123852789279467e-05, -1.212385278923783e-05]，严格条件false，不事后放宽；差值低于原D2guard .0001822717960032553，不能另称可分辨动作质量下降。

完整306：**18 DOWN /0 UP /1非零UNRES /287 EXACT；raw19降/0升**。全19个变化值如下；其它287精确不变，JSON保留完整原单位/方向/数值，不池化成总分。

| 原key | baseline成本 | 端点成本 | 原分辨状态 |
|---|---|---|---|
| GT20_std002/world/RightHand/all34/pair_RMS | 2.5170930046861777 | 2.5133255599884183 | DOWN |
| GT20_std002/world/RightHand/all34/pair_max | 3.6537716079034404 | 3.6443889843586206 | DOWN |
| GT20_std002/world/RightHand/free_internal/pair_RMS | 2.418548808339944 | 2.4113496893624387 | DOWN |
| GT20_std002/world/RightHand/free_internal/pair_max | 3.264513478391347 | 3.255130854846527 | DOWN |
| GT20_std002/world/RightHand/all34/derivative1 | 0.038668590350676546 | 0.03863559209154793 | DOWN |
| GT20_std002/world/RightHand/free_internal/derivative1 | 0.07346511852035403 | 0.07340945051243453 | DOWN |
| GT20_std002/world/RightHand/all34/derivative2 | 1.1397055786891461 | 1.117687730232364 | DOWN |
| GT20_std002/world/RightHand/free_internal/derivative2 | 1.7227179600325528 | 1.6761651317687751 | DOWN |
| GT20_std002/world/RightHand/all34/derivative3 | 39.50814166352288 | 38.737420595228684 | DOWN |
| GT20_std002/world/RightHand/free_internal/derivative3 | 85.44351999269591 | 83.62581839922848 | DOWN |
| GT20_std002/pose/3 | 0.017965619063139295 | 0.017942586853029695 | DOWN |
| GT20_std002/pose/4 | 0.08640013867398766 | 0.08637079692688321 | DOWN |
| GT20_std002/pose/5 | 0.08317966878360691 | 0.08316659369306227 | UNRESOLVED |
| GT20_std002/world_vector/RightHand/all34/derivative1 | 0.17909445924227224 | 0.17827736026052793 | DOWN |
| GT20_std002/world_vector/RightHand/free_internal/derivative1 | 0.27035481488766727 | 0.2689804351169613 | DOWN |
| GT20_std002/world_vector/RightHand/all34/derivative2 | 3.497023899457899 | 3.467495416414016 | DOWN |
| GT20_std002/world_vector/RightHand/free_internal/derivative2 | 5.1416985549136 | 5.088089967908117 | DOWN |
| GT20_std002/world_vector/RightHand/all34/derivative3 | 89.70437562721172 | 88.73482516039459 | DOWN |
| GT20_std002/world_vector/RightHand/free_internal/derivative3 | 131.6622286536428 | 129.79746000855624 | DOWN |

唯一非零UNRES是pose5，0.08317966878360691→0.08316659369306227rad，仍不升级显著改善。30cos为**6右all/free升、0降、24exact、0unknown**；3crossing记录精确，cold/左侧控制精确。原生9项loss与E表情明确为**复制held-model负控制**，不是新几何端点neural loss重算；表情保持不构成表情模型改善。重叠窗口非独立样本。无rawUP是这个样本/域的输出证据，尚无自然度、语音协调或神经参数可实现性证据。

## 资源、状态及冻结范围

固定.158主机/账户/原指纹，无其它服务器。本机仅源/元数据协调，4源审查、8gate负例、18域负例、26字面依赖删除负例通过；原readout/FK/pose函数AST精确保留。新180whole/150worker/15exit，CPU4/RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32GiB/freeGPU10RAM16disk48、prep180分计。

whole **13.547秒**、worker **10.468秒**、退出回读 **1.329秒**；准备传输 **4.453秒**、初始主机/运行态probe2.328秒另列。SLSQP .078秒含worker不重加。本机工程/协调/发布未全计时，非零；旧3小时不carry，无下轮预算。

模型1/checkpoint1/features1包4数组/labels1包7数组/随机2/native2/fullnative9loss2，**0AD、55Gram、10post、1SLSQP、1AA提议状态、1端点、FK5/Torch5、向量tuple48**，缓存梯度10行/晚99坐标/零行2。0新FD、旧端点重评分、候选NN、参数GAD/拷入/训练/持久更新。legacy optimizer计数0指无torch参数优化器；一次标量SLSQP另列，内部函数/矩阵操作不冒充55Gram。

输入哈希3777289108bytes，completion前输出441288bytes，18回读总445016bytes。RSS采样峰/最终2187350016/2187350016bytes；CUDAallocated/reserved峰741549568/765460480bytes；worker/external family峰18847398381/18846678326bytes分列。模型SHA `47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`前后相同；参数/buffer/requiresgrad/emptygrad、Python/NumPy/CPU/CUDA RNGflags/platform恢复，finalfamily PASS、native双0/无强停/noalive/18SHA。

5957继承绑定逐字保留，旧数据/权重/SHA/STOP/claim/未知计数、I/AT负结果和讨论v5保持；原neural/v194/v188未知不回填。不改默认、不commit/push、不加训。v203与v205固定提议均关闭，不重缩放/扩基；未证明整个右域或神经空间不可行。

## 唯一下一步

`NATIVE_G_OUTPUT_HEAD_TWO_ROOT_ROW_RANK_REACHABILITY_CERTIFICATE_OR_CLOSE`。现在最重要的未知从“输出域能否同时改善这些样本读出”转到“原生共享G输出头是否允许这样的时间支持”。先做**源审计加两基点隐藏激活的行满秩证书**，不构造参数候选或重跑关闭端点。

源限定G末端共享线性头、E先于G且无G→E反馈，原生固定两根/各34帧与相同YZ/sem/person/t=.25；只捕获实际terminal head输入H，若存在CFG则先源证明正确的effective affine设计，否则fail closed。X=[H,1]预期68行。一次SVD仅提议右逆R；Float/80位有向Decimal核验`||I-XR||∞<1`才证明**精确表示矩阵的实数行满秩**；失败记UNRESOLVED，不调阈值/正则化/重试，不作全局不可达结论。证书可说明固定样本任意时间输出目标在理想头仿射域可表达；条件公式ΔV=XΔΘ、Δx0=−tΔV、非零std的理想物理affine映射，与实际FP32/小范数/参数预算/泛化和质量分开。

一单元完成源闭包/负fixture、可执行worker/controller、4审查及一次native2激活；0AD/FK/FD/新物理端点/显式位移求解/参数候选/训练。新180whole150worker15exit/soft120，CPU4及本轮原资源上限，预测60秒、prep180单计，输出总4MiB单1MiB（必要binary数组+SHA），资格/资源/恢复/native双0/noalive/SHA全门，失败不可变不重试。**本轮不发下一预算**。自然度、协调、历史FM原因与全部旧未知保留。

证据：[新域与缓存bank](../../logs/c010_late99_compensation_CPU_20261110_v1/readback/late99_gradient_bank_and_support.json)、[后验](../../logs/c010_late99_compensation_CPU_20261110_v1/readback/actual_endpoint_postverification.json)、[有限假说](../../logs/c010_late99_compensation_CPU_20261110_v1/readback/finite_hypothesis.json)、[完整306](../../logs/c010_late99_compensation_CPU_20261110_v1/readback/all306_comparison.json)、[30cos](../../logs/c010_late99_compensation_CPU_20261110_v1/readback/all30_cosine_comparison.json)、[全代价](../../logs/c010_late99_compensation_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[完成入口](../../logs/c010_late99_compensation_complete_JSON_20261110_v1/final_state.json)。
