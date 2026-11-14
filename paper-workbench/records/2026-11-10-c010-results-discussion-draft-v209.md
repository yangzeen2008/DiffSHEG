# C-010 结果与讨论 v209

2026-11-10；承接[v208](2026-11-10-c010-results-discussion-draft-v208.md)。**原生primary FM项在固定t/掩码下，对物理AA误差的实数二次度量确为逆标准差平方加权；右9通道同帧曲率比约2491.72。** 本轮核验18系数、18输出误差Hessian对角项；不是头参数Hessian、完整九项或历史训练主因证据，0模型/数组/梯度/新质量。

## 原生源码链与公式

`NATIVE_PRIMARY_FM_PHYSICAL_AA_QUADRATIC_METRIC_SOURCE_CERTIFICATE_OR_CLOSE`。绑定trainer/safety/prefix/flow/config与既有stdJSON；为确认真实valid34和native pred/target别名，额外只读绑定原native评估worker源码，不执行它、不读旧端点输出。weighted_prediction_mse对G平方和仍除**全192维**，E独立expression_weight；trainer依prediction_frame_mask及_masked_batch_mean按每个有效样本自由帧平均，最后primary乘1000。原配置flow/prefix/free_only=true、expression-mode=false、split141/net192/rot6d=false，实际native src_mask全1×34、known0/20，所以cold/free帧34与warm/free帧14。known20帧的primary系数由loss掩码归零。

原FM桥xt=(1−t)x0+tZ，target_v=Z−x0、pred_x0=xt−t*vhat。精确整数多项式核对得到clean误差=−t*r，r=vhat−(Z−x0)。物理AA affine的mean相消，e=σ*(pred_x0−x0)=−tσr。故**理想实数固定t=.25**：

`L_primary,G = 1000/(192*nfree*t²) Σ_free,c e_fc²/σ_c²`（另有held E贡献）。

以下系数均是**每个stratum的loss_model_pred、在诊断0.2cold/0.8warm混合权重之前**。它是独立AA误差坐标的欧氏二次式，非SO3测地线或world FK度量。完整80Decimal表在证书JSON；本表保留Float区间，单位coefficient与Hessian均为相应loss/rad²。

| stratum | 通道 | 二次系数 | 输出误差Hessian对角2×系数 |
|---|---|---|---|
| no_prefix | 9 | [24509.805017242263, 24509.8050172423] | [49019.61003448452, 49019.610034484605] |
| no_prefix | 10 | [981.3472296497429, 981.3472296497446] | [1962.6944592994855, 1962.6944592994894] |
| no_prefix | 11 | [461.7269122306862, 461.726912230687] | [923.4538244613723, 923.4538244613741] |
| no_prefix | 12 | [13.988344682350563, 13.988344682350586] | [27.976689364701123, 27.976689364701176] |
| no_prefix | 13 | [27.437724326765355, 27.4377243267654] | [54.875448653530704, 54.87544865353081] |
| no_prefix | 14 | [46.307198335350144, 46.307198335350215] | [92.61439667070027, 92.61439667070044] |
| no_prefix | 15 | [17.810402951515137, 17.81040295151517] | [35.620805903030266, 35.620805903030345] |
| no_prefix | 16 | [9.836502274068227, 9.836502274068243] | [19.67300454813645, 19.67300454813649] |
| no_prefix | 17 | [15.503968032304504, 15.503968032304531] | [31.007936064609005, 31.007936064609066] |
| GT20_std002 | 9 | [59523.812184731214, 59523.8121847313] | [119047.62436946241, 119047.62436946262] |
| GT20_std002 | 10 | [2383.27184343509, 2383.271843435094] | [4766.543686870179, 4766.543686870189] |
| GT20_std002 | 11 | [1121.3367868459522, 1121.3367868459543] | [2242.673573691904, 2242.673573691909] |
| GT20_std002 | 12 | [33.97169422856565, 33.97169422856571] | [67.94338845713129, 67.94338845713143] |
| GT20_std002 | 13 | [66.63447336500158, 66.6344733650017] | [133.26894673000314, 133.26894673000342] |
| GT20_std002 | 14 | [112.46033881442179, 112.46033881442196] | [224.92067762884355, 224.92067762884395] |
| GT20_std002 | 15 | [43.2538357393939, 43.253835739393985] | [86.50767147878778, 86.50767147878798] |
| GT20_std002 | 16 | [23.888648379879978, 23.88864837988002] | [47.77729675975995, 47.77729675976005] |
| GT20_std002 | 17 | [37.65249379273951, 37.65249379273958] | [75.30498758547901, 75.30498758547917] |

同帧最大/最小系数比Float[2491.7195497282564, 2491.7195497282582]、Decimal['2491.7195497282572791854121050409258800192072961864718648829077099368306104230740', '2491.7195497282572791854121050409258800192072961864718648829077099368306104230741']，与v208归一化比精确复现。**v208比的是理想最小头参数成本，本轮比的是真实primary源定义的输出误差曲率，数值相同不把两种Hessian混同。** 神经参数pullback、其它9项、Adam与训练历史仍未知。

## 不可越过的因果边界

非零误差e附近有限增量δ的变化为Σc(2eδ+δ²)，不是仅Σcδ²。两个精确整数truthfixture：e=1、δ=−1得到−1；e=1、δ=+1得到+3，二者δ²都为1。实际基点交叉项本轮未读取/测量，不能凭等增量能量断loss升降。

`t⁻²`来自物理误差坐标变换：固定模型残差r时e=−tσr会抵消它。原训练t随机且输入/条件/残差随t变化，t=0误差图不适用，**不由此推风险发散或t导致抖动的历史因果**。原FP32乘加也不被理想实数恒等式认证为逐位相等/梯度误差界。

本轮减少了“实际primary是否具有该物理误差各向异性”的源码不确定性，为新的目标对照提供直接依据；尚未测原生网络响应。原v205306/30cos、严格D2半收益Hfalse及固定提议关闭、I/AT/讨论v5负结果、原neural/v194/v188 RNGflags和自然度协调未知全部保持。

## 全部成本与恢复

仅固定.158主机/账户/原指纹，启动前无研究Python。4绑定源审查、8gate/12源/9依赖删除负fixture先于激活；18coeff18Hessian/两strata比值/一个精确多项式身份/两个有限cross truth。0NumPy/Torch/数组/model/AD/FK/FD/solver/候选/端点/训练/更新，0本机科学核。

新30whole15worker15exit/soft12/forecast8，CPU1/RSS256MiB/input512KiB/output总单1MiB/family32GiB/freeRAM16disk48/prep180分计。whole **3.250秒**、worker **1.031秒**、退出回读 **1.156秒**；准备传输 **2.250秒**、初始probe1.735秒另列。本机工程/协调/发布未全计时非零，旧3小时不carry，无下一预算。

输入哈希264899bytes，completion前输出42125、全部11输出43271bytes。RSS采样峰28807168、最终28815360bytes分列，稍大最终不覆盖旧峰；worker/external family峰18846565341/18846252931bytes、family两次检查。PythonRNG未变/无数值库/finalresource PASS/native双0noalive11SHA。

6204继承绑定与旧数据权重SHA/STOP/claim/未知计数逐字保留，不改默认、不commit/push、不操作其它服务器。

## 唯一下一步

`NATIVE_NORMALIZED_VS_PHYSICAL_PRIMARY_GPRIVATE_MATCHED_RADIUS_FINITE306_CAUSAL_PROBE_OR_CLOSE`：用本轮新直接源证据提出**新的目标级有限因果对照**，不重试旧W544/两基锥/旧固定G候选，不自动训练。原normalized primary L_N与仅G通道σ²/mean(141σ²)加权的physical primary L_P，在相同两根输入/.2cold+.8warm下各测一次G-private（encoder_ges）梯度；E/shared固定，原完整9项评分函数不替换为L_P。

一完整可执行单元：精确baseline、原primary下降、physical下降、physical反向控制四状态，各两根，最多8native/8完整9项/2G-private VJP/3临时FP32状态与3恢复、SciPy/TorchFK各≤16、对向参数符号控制一对、物理FD0，无ODE/训练。**新诊断半径规则**r=1e−5*原Gprivate参数L2（10ppm，相同请求半径），不是旧cap或头包络导出的许可。三臂均由精确baseline直接构造，不累积/换剂量/搜索；实际表示norm须距r与彼此≤2%才资格因果匹配，否则记UNRESOLVED关闭，不调半径。完整实际deltaSHA/norm/dot符号、所有原306/30cos/9和E/源身份控制均保留，finally参数buffer/gradflags/RNGflags/hooks/optmode/platform完整恢复。

冻结假说：physical下降臂的4warm右幅度GT误差和freeD2全部原guard DOWN、全306 resolvedUP0且rawUP0、cosDOWN0/UNKNOWN0，E/源控制全过。原primary和反向臂无论成败都完整保留，任何rawUP阻止联合质量宣称；单一固定探针失败只关闭该探针，不推σ²目标空间不可行或训练准入。不宣称自然度/协调/泛化/整段ODE质量。

4源审查/完整闭包与objective/Gprivate/实际半径/每臂从baseline/评分与finally负fixture先过；新180whole150worker15exitsoft120/forecast60、CPU4/RSS16GiB/CUDA10allocated11reserved/input8GiB/output4MiB单1MiB/family32/freeGPU10RAM16disk48/prep180单计。失败不可变不重试，旧闭合路线与未知保持。**本轮不发下一预算或启动参数状态**。

证据：[源资格](../../logs/c010_primary_AA_metric_CPU_20261110_v1/readback/source_qualification.json)、[18项证书](../../logs/c010_primary_AA_metric_CPU_20261110_v1/readback/primary_metric_certificate.json)、[全成本](../../logs/c010_primary_AA_metric_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[下一完整单元](../../logs/c010_primary_AA_metric_complete_JSON_20261110_v1/next_single_unit.json)、[完成入口](../../logs/c010_primary_AA_metric_complete_JSON_20261110_v1/final_state.json)。
