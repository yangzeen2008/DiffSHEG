# 决策日志


## 2026-10-18 D-270：记录三个候选创新方向，不晋升未验证方法

用户欢迎新的创新点并要求“进行记录”。将证书驱动按需参数方向扩展（C-063）作为优先设计方向，分区域时变强度与形态联合建模（C-064）作为生成结构方向，保表达强度的联合评估（C-065）作为配套实验贡献。区分E316/E394/E396/E397的既有事实与新算法假设；不将执行器修复、错误约束纠正、FM加约束或梯度投影本身包装成首创。保留完整物理导数、原门限、来源隔离和同预算对照要求。

本次只写工作台，不改论文正文或训练/默认推理，不新增实验号、求解、参数点或GPU。原下一步仍是E397三条真实幅度下界的CPU结构复核；新算法尚未获效果验证。查新尚非穷尽。见[候选清单、证据与验证方案](records/2026-10-18-evidence-driven-innovation-candidates.md)。


## 2026-10-16 D-269：在CPU范围推进论文核心方法图，保留参数信息缺口

已有材料不能补造缺失区域的真实参数响应。本轮完成图3-1的网络/训练/生成矢量导出和图文，修正τ方向表述，明确默认SG与诊断完整物理参考图的区别；保留科学结果与原文件，E314仍未授权/未启动。不增实验号、训练或质量主张。见[R004](records/2026-10-16-principal-method-figure-delivery.md)。


## 2026-10-16 D-268：停止把固定旧Adam方向的单一缩放作为区域线性修复

已有四点的84数值导数重算一致，保留42行及19合法区域；5行要求正t、18行要求负t，两固定分辨率均冲突。源顺序左臂10:20与左手指full构成正权不等式矛盾，六解剖子集也各自不可行。只排除该固定d的数值线性模型，不宣称原E305恢复方向、完整参数空间或真实有限路径全部无解；不挑步长、新权重或新点，不启动E314。后续须有不同方向及逐区域联合信息，仍需原有限质量门。见[R003](records/2026-10-16-fixed-direction-interval-conflict.md)。


## 2026-10-16 D-267：补足逐区域一阶信息，真实参数正交分量不直接转成候选

完整八梯度文件复核，左手指full法向相对六M梯度的正交平方范数8.794/79.194（11.10%）；六组内积近零、区域非零，已知七参数行数值独立。说明旧聚合一阶响应不能确定区域响应，不能从旧方向缩步失败推断参数空间无自由度；仍无全42或有限质量保证。投影坐标只做几何诊断，不选训练权重/步长，不导出完整残差或提案，不启动已拒GPU采集。见[R002](records/2026-10-16-real-parameter-regional-information-gap.md)。


## 2026-10-16 D-266：原修正对左手指full的一阶方向已恶化，保留CPU范围及逐区域条件

真实整段参数法向对原δ配对+0.001706，已有真实能量+0.001809；组级M配对仍负，由六分块加权合计抵消整段正项。端点分解把模型有限响应与物理能量曲率分开，原方向α≥0在线性上界下不可行，但不声称真实非线性路径无解。原六组分量线性配对不是新消融或系数选择，不调步长/阈值/权重，不启动已拒E314 GPU采集。见[R001](records/2026-10-16-left-finger-first-order-sacrifice.md)。


## 2026-10-15 D-265：用户选择停在完成CPU方案，不启动E314首批GPU

直接答复“先停在已完成的CPU方案”。保留E313真实信息复用与E314启动前准备，首批未授权/未消费，新GPU/参数地图/更新0；后批/求解/训练亦未授权。此前待授权文字为当时准备状态。见[原执行决定](../logs/e314_first_basis_batch_20261015/execution_decision_v1.json)。


## 2026-10-15 D-264：仅首批六左臂基行与虚拟第七行，完整30分钟协议待新授权

同真实锚点/原参考图，六原生VJP/6400调用与7.49GB导出，CPU全坐标恢复left_arm10:20并复用四点做21项检查；一次Job、原STOP/关闭和新进程CPU共用1800秒。原初始化/前向/检查点与恢复代码保持，启动前通过，实际未运行。后五批/求解/训练不自动授权。见[R011](records/2026-10-15-first-six-region-basis-batch-prepared.md)。

## 2026-10-15 D-263：复用六聚合地图，35新直接基行与六虚拟恢复行保留全部42区间

真实输出恢复/七全参数图21项方向检查通过；仅输出空间秩42/已有7组合，不称参数秩42或VJP下界。固定原链式系数消元，不改变约束。v2额外直接核验系数放大最大的other_facefull，初版左臂检查计划未消费且保留；新GPU前冻结，避免由小输出误差宣称参数恢复上界。35+1预定新回传，存储少6.24GB，不转为GPU/训练速度估计。见[R010](records/2026-10-15-region-gradient-information-reuse.md)。


## 2026-10-15 D-262：单区域固定参数方向数值校准通过，结论不外推42图或有限质量

四个真实点、两个固定中心导数与已有156M参数配对及互相一致的三项3/3，所有成本共用原1200秒截止。原状态/资源恢复，新VJP/求解/训练更新0。保留全部检查，不调h或阈值、不挑点；下一明确逐区域完整信息和剩余方向覆盖资源，不自动生成修正或训练。见[R009](records/2026-10-15-single-region-parameter-numerical-result.md)。


## 2026-10-15 D-261：旧固定参数方向四点校准，已有VJP直接复用

使用早已固定的joint_Adam单位方向及原1e−4/5e−5导数尺度，只运行同拒绝点的四个真实微扰。两完整地图内积相同，参数数值结果尚未取得；原源码/8窗口前缀契约及一次Job/共享20分钟总截止准备通过。失败记录未解决、不自动缩h或追加点，不重跑VJP/求解/训练。E311单次授权已消费，新GPU四点需明确预算授权。见[R008](records/2026-10-15-single-region-parameter-numerical-probe-prepared.md)。


## 2026-10-15 D-260：单区域实际参数接口等价和成本准入，下一为参数数值方向协议

两次原生VJP在完整物理参考图上完成，156M坐标超差0、3200调用，共用1200秒内完成CPU复核和原资源关闭。只准入该单区域实现等价与实际成本；不宣称参数数值校准、42图成本或质量通过，不自动求解或训练。保留E308候选STOP。见[R007](records/2026-10-15-single-region-two-path-parameter-cost-result.md)。


## 2026-10-15 D-259：固定左手指完整区域先做双路径真实参数等价与成本，不扩为42图

原模型/检查点和源状态恢复代码保持，CPU固定法向路径与GPU直接物理能量路径各一次实际VJP，共3200预定场求值。完整156M坐标比较和实际成本审核共用新1200秒截止，原STOP/关闭及新父进程阶段保留；无参数数值微扰、求解或训练。启动前检查已通过，新增真实参数回传需要独立20分钟授权，当前未实际运行、成本未知。见[R006](records/2026-10-15-single-region-two-path-parameter-cost-prepared.md)。


## 2026-10-15 D-258：准入42真实输出法向，完整参数阶段先做实际成本而非自动42图

42非零法向、168微扰及14表情解析通过，19合法区域保留；重建六GPU已存输出梯度并绑定真锚点，加载全坐标一致。只准入输出输入文件，不准入完整参数VJP/有限质量。原生参数回传接口源码检查完成；下一固定单区域实测完整图/参数/成本，42图52.43GB导出规模不转为时间估计。初CPU索引错误旧失败保留/r2同规则修复，物理算子保持，新GPU/更新0。见[R005](records/2026-10-15-individual-interval-output-normal-bank.md)。


## 2026-10-15 D-257：先完成已有输出的取舍归因，逐区域设计不自动进入GPU

旧23区域修复10/残留13、无新活动失败；CFM22旧退化修复同时19新增。左手指full平方项增加盖过局部块改善，嘴部接缝自身动态能量增加。84已存门、144独立原始face指标/12幅度通过；论文4.13/5章交付。后续直接42能量区间仅数学设计，六聚合地图不能恢复区域法向，缺真实图/新成本协议，不新求解或调参；本轮GPU/更新0，旧STOP及失败回执保持。见[R004](records/2026-10-15-region-restoration-attribution-and-thesis.md)。


## 2026-10-15 D-256：已保存真实输出独立CPU复核，保留原执行失败并停止有限候选

修正点800调用完成并保存raw，末尾校验截止导致原worker成功回执缺失。另获准纯CPU5分钟，33.297秒完成126独立活动、156M保存位移及原42/173门。29/42通过但13违反，对CFM39退化，左手指越界函数增大；输出局部科学STOP，原GPU整链不准入。六组平方越界函数一阶预测为负值，实际非负要求余项至少等于原M，不能把一阶恢复当作有限保证。资源闭、更新0，论文实际结果交付。见[R003](records/2026-10-15-saved-restoration-output-quality-result.md)。


## 2026-10-15 D-255：六组一阶修正成立，保留实际点未完成边界

六图/唯一修正已复核，原30分钟协调器工厂复用错误保持失败，独立CPU进程完成地图和求解。另5分钟固定点任务在270秒截止，只完成原起点；没有42/173实际修正点结果，不作科学通过或拒绝。资源闭、更新0；后续只计算现有修正点并复用已核验起点，需要新执行授权。见[R002](records/2026-10-15-all-region-restoration-proposal-and-point-stop.md)。


## 2026-10-15 D-254：保留20分钟失败单例，明确授权独立30分钟整链

两版各2/6VJP、四次真实回传；两个原full地图312M逐位一致，存储调整不称吞吐修复。新六阶段实测外推1174秒超旧worker1080，主动STOP/实际总调用UNKNOWN、完成阶段至少6400，源文件及所属资源复核；无部分地图准入/新有限点/学习更新。用户明确批准一个30分钟零更新单例；新原生1800秒schema与各阶段共用原始截止时间，原20分钟schema保持，E305只六图/一次修正/原42及173门、不自动重试。见[R001](records/2026-10-15-restoration-resource-stop-and-storage-equivalence.md)。


## 2026-10-14 D-253：精确分解有限越界，下一覆盖42区域的一次新参数恢复

42端点平方恒等式及126物理能量通过，Q非负但五组N负，不将余项全称正曲率或拟合安全margin；左臂full通过仍两块失败。六组七区域越界函数真实输出VJP非零，固定两尺度12/12通过。下一临时拒绝点六完整参数VJP，最小范数δ满足m·δ≤−2M（平方形式），只一次真实有限42/173门；设计未签发执行器，无迭代/缩步/权重搜索、旧候选STOP保持。本轮CPU网络/参数VJP/更新0，论文独立增补。见[R035](records/2026-10-14-finite-energy-decomposition-and-restoration.md)。


## 2026-10-14 D-252：新高阶校准仅准入本例提案输入，六full唯一有限候选停止

原h/h2门32/36保留，新固定h/4点与两高阶估计54/54核对、相互一致性及18原阶通过，显式新输入契约不消费旧计划或宣称误差界/质量。六full最近点729活跃集/156M坐标和KKT通过，五上界活跃、CFM/联合反向配对仍负；真实唯一scale1点42活动区23违反、对CFM42/173退化，尽管pose相对CFM约降18.95%仍未过原联合门。新候选STOP，不按余项缩步/调权或重跑。7200实际调用/资源关闭/更新0累计6；首次worker构造NameError在模型前发生，原失败保持/r2源码等价修复；新论文4.12/5章交付。下一具体非线性机制或正式比较/方向贡献证据。见[R034](records/2026-10-14-nested-calibration-and-six-group-finite-result.md)。


## 2026-10-14 D-251：保留六组32/36未准入，先调查数值截断，不消费多组投影计划

五新完整VJP/右手指复用，共936M坐标；固定双尺度32/36、4物理导数失败均在原活动方向，误差比约4且事后外推残差小，但无第三尺度/误差界，原门不改。旧条带完整参考一阶0.010113在上限内，实测0.013121仍越界，余项0.003008不能拟合下一尺度。最近点规则/源码提前固定，all36不足不启动求解、候选或有限试跑。GPU父611.375秒/5600调用/资源闭，CPU预算失败保留、r2同预算流式复核；更新0累计6、默认/冻结论文保持，新增论文讨论。见[R033](records/2026-10-14-six-group-physical-gradient-and-finite-boundary.md)。


## 2026-10-14 D-250：物理监测采用完整当前及生成历史依赖契约，训练策略保持

完整参考图在三方向、两固定尺度下通过6/6物理导数核对；仅恢复当前条件的参考通过2/6。三实际模型普通前向和两检查点前向的完整窗口/前缀/掩码/提交值一致，物理监测梯度契约在此单例完成验证。 全图三方向两尺度6/6只准入本单例物理一阶导数，不准入有限质量、全空间或训练；原CFM反向政策不自动改。旧提案STOP、四项质量导数未收敛保持。真实5600调用/两完整VJP/源状态恢复/资源闭，更新0累计6，论文独立增补。见[R032](records/2026-10-14-full-forward-condition-and-generated-history-gradient.md)。

## 2026-10-14 D-249：先复核真实前向物理梯度，停止用原VJP残差直接设计非线性保护

两实际尺度下Adam/中心化方向的活动导数与原VJP约−5.20%/+5.16%，活动法向通过；完整质量519尺度配对4未收敛，不放宽h/容差。有限矩阵两尺度两算法余量0、文件对偶核对，但不当真实全参数不可行结论。实际x0表情条件detach及活动VJP表达分支0支持与失配一致，因果隔离未完成。现行残差包含一阶契约错配可能，旧输出/KKT数据保持；下一原图与单处detach参考真前向parity/完整物理VJP，参考仅源码编译、未形成可启动协议，原训练策略/default不改。GPU父951.25秒/资源闭，CPU导出FAIL保留/r2修复，提交更新0累计6；见[R031](records/2026-10-14-real-directional-derivative-and-stop-gradient-contract.md)。

## 2026-10-14 D-248：单条带最近点一阶通过但真有限质量失败，停止固定提案

全156M投影文件误差0，a·v到上界0.0111104，原CFM/联合仍严格下降且非零；新投影实际激活。真输出右手指幅度从未投影1.239改善到1.083，但仍超过允许1.062，越界能量0.00201083；左右臂pose相对CFM/联合退化，完整门对起点104/CFM58失败。保持scale1/原0.125，固定单约束提案STOP，不按剩余拟合scale/epsilon、不调lambda/扩步重跑。多组/非线性机制待具体设计，当前不准入训练；1600真调用/资源闭、提交更新0累计6。论文讨论补充和图已交付，三冻结稿保持。见[R030](records/2026-10-14-single-activity-strip-real-finite-result.md)。

## 2026-10-14 D-247：把单边方向边界转入论文，先明确双侧有限准入再设计新候选

原配对幅度误差门等价于双侧能量区间，独立168标量/126分类一致；两已存点各16上界/4下界违反，右手指线性增量也超上界。事后规则不等于新预注册验证，多组条带/零进展/完整有限门仅设计，未生成修正位移或新学习协议。新增论文4.11及5章、科学图，原两稿和候选STOP保持。本轮GPU/更新0、累计6，不重复执行器/同例梯度验收、不开scale/权重搜索；下一先提出具体新机制或推进正式论文其余证据。见[R029](records/2026-10-14-two-sided-activity-interval-and-paper-update.md)。

## 2026-10-14 D-246：完整联合方向通过但有限点质量未过，停止固定候选

真实原CFM/B1三完整156M图复核，固定原CFM+0.125中心化B1的源Adam位移活动配对+0.0191766，保护未触发。原生临时点实际活动增加0.0293603、幅度/GT0.938→1.239且pose误差增加；联合对CFM完整173门23相关退化、72连续性误差降低，数值变化很小仍按原容差0 STOP，不计作独立样本或显著收益。完整CFM/B1与有限点缺口已关闭，不重复执行器验收、不扩步/调lambda；未触发保护不能宣称有效，先转方法局限或设计有区别的多组上下界/有限尺度准则。两个GPU任务exit0/资源闭、无step/提交更新、累计6，正式质量未晋升。见[R028](records/2026-10-14-original-cfm-b1-joint-and-finite-point-review.md)。

## 2026-10-14 D-245：约束检查移到最终参数位移，当前离线辅助提案不转训练

真实a·c0.717经参数投影到约0；沿用源Adam历史、原clip/LR后拟议位移仍a·u−0.01942，最终有符号位移投影后约0。完整312M原生Adam提案另一公式超差0，156M最终文件及原partial前缀通过，源moment hash/计数1510保持。首轮CPU预算失败保留，另一次流式复核和补齐成功，无源提案重跑/GPU/更新。只支持已见单约束/辅助输入的一阶可行性；下一完整原CFM和其B1状态下活动梯度/成本必须绑定，不能用B0梯度承诺B1保护，未获训练准入。见[R027](records/2026-10-14-parameter-projection-adam-and-final-displacement.md)。

## 2026-10-14 D-244：真实参数活动方向已核验，保持零更新与训练未准入

真实模型回传后仍出现活动下降的一阶方向，输出投影不能单独作为训练保护。原输出配对3.3135296e-06→-1.5881868e-22，真实参数配对2.3723237→0.71700968。完整E9 cold60输出与归档相同、三实际VJP/4000field、全部552参数/三个156M映射复核，模型/RNG/buffer及资源闭；仅该已见案例负梯度方向，不是原CFM/Adam或学习质量。v1时钟启动前拒绝保留，r2收紧20分钟执行一次、更新0累计6，不按输出投影自动开训。见[R026](records/2026-10-14-real-activity-projection-parameter-pullback.md)。

## 2026-10-14 D-243：输出活动投影通过，下一检验真实参数回传，不据此启动训练

288真实原物理活动约束中102项不足、90项原方向继续收缩，输出投影修正90项且保留静止抑制/配对起动；348活动VJP、216手势方向差分和374数组复算通过。该投影是输出cotangent变换，q·g′≤0不保证qᵀJJᵀg′≤0；解析反例严格成立，原CFM/Adam尚未检。下一单独设计未更新E9 cold/full右手指的三个真实参数VJP，先归档匹配、完整552地图、原状态恢复与资源上限，设计未可运行/未GPU。不能宣称训练活动保护或新质量，也不按旧候选开训。见[R025](records/2026-10-14-physical-activity-projection-and-parameter-boundary.md)。

## 2026-10-14 D-242：方向梯度通过但幅度冲突仍在，不按中心化重建单独开启训练

中心化物理旋转/归一化表情配对重建通过288真实组、50输出VJP、132另一实现方向导数，24边界分组均有梯度。但表情P+G−2I在P<G而I<P时仍偏好径向收缩，32真实案例有17个局部反例；仅支持方向目标的局部检查，不是幅度保证或模型质量。下一明确方向与活动约束冲突的处理及联合原CFM路径，再查真实参数梯度与零更新成本；不调权重/扩步或复活旧候选。见[R024](records/2026-10-14-centered-motion-direction-and-amplitude-conflict.md)。

## 2026-10-14 D-241：相对活动能量公式在两个关键边界失效，停止独立保护候选

F=(P-G)^2/(P+G)^2在八个实际输出单位/288组能量上可微且输出梯度非零；动态GT对完全静止预测loss1/梯度0，静止GT对多余真实运动loss1/梯度约1e-18。324标量导数证明：前者是能量对输出的零导数，后者是G0导致公式恒1，联合零点无连续扩展。只否决这个公式作为独立活动保证，不否决全部幅度正则或联合CFM效果；不调epsilon/权重、不开GPU。下一先明确CFM等方向信号的起动作用与quiet/nearquiet尺度，并检查联合目标，不能仅复制诊断幅度float/no_grad指标。CPU17.3秒/646.4MiB、22输出VJP，累计实际更新仍6，两论文保持；见[R023](records/2026-10-14-relative-activity-objective-boundary-audit.md)。

## 2026-10-14 D-240：真实重建消融接近基线但未过联合门，关闭固定配方并交付论文修订

用户直接回复具体2更新/20分钟启动问题，唯一新组实际2step完成，父608.8秒/7002调用/4VJP、原资源闭；全model/Adam起点及初始轨迹/首CFM与历史一致，历史全局RNG不声称复原。CPU990比较行/32buffer/新完整权重核验一致，cold34/self57相关回归、主要数值变化很小，仍按冻结容差0 STOP。重建组活动接近baseline，全8组明显更压缩，但baseline/self原有活动不足仍在；新增导数块的局部作用更明确，不证明单项根因或等范数因果。两配方均关闭，不调lambda/扩步/重跑/pilot。另存论文修订稿新增4.10及更新5章事实，原88504字节正文保持、默认配置与主比较边界不改。下一仅论文收尾或有区别的新机制设计。见[R022](records/2026-10-14-reconstruction-rollout-ablation-result.md)。

## 2026-10-14 D-239：只补重建型滚动组，保留历史参照及原20分钟边界

三组新跑估计超原20分钟，不提高上限或重复已拒八分量；固定两个保留项各0.125，其他新增rollout导数项0，原CFM时序项不删。只准备一个最多2更新组，E287完整基线与full8输出为历史参照；模型/Adam起点精确匹配、局部seed及完整初始输出byte parity，全局历史RNG仅hash无法恢复不声称同一。18次真实保存输出VJP/12数组115200值、原CFM/Adam/B1 AST保持及协议CPU审查通过，完整新参数VJP/真实更新尚未执行。固定7002调用/4VJP、1200/1080/1105秒/6GiB CUDA/8GiB RSS、单次消费/失败unknown计数；新组仅对原基线完整330项容差0判定，full8比较仅描述且旧STOP保持。协议已准备未消费；按此前边界下一仅明确启动这个本机2更新/20分钟局部消融，非6更新/pilot/长训。见[R021](records/2026-10-14-reconstruction-rollout-ablation-prepared.md)。

## 2026-10-14 D-238：把真实学习反例转为论文证据，分开匹配误差和自身动态

E288由保存原始输出计算432组预测能量/GT能量/内积/匹配误差，另一NumPy-SciPy实现1728标量复核通过。候选手势自身jerk/GT约0.420/0.409、右手指幅度/GT0.368/0.152、表情0.536/0.429；原误差收益不能独称恢复动态，同时归一内积改善也不应忽略。E287已有33/40回归及STOP保持，不用分解量选权重或反事实修复。交付4.10结果和5章边界转写稿、图/全部分组，正式正文冻结保持，当前实验入口更新。下一研究设计区分rollout重建与新增导数项，尚未制备可启动协议/授权新更新；一片一seed重叠与作者自检边界保持。见[R020](records/2026-10-14-rollout-learning-tradeoff-and-paper-transfer.md)。

## 2026-10-14 D-237：四次真实更新有连续性收益但联合质量回归，关闭固定候选

用户对具体4更新/20分钟启动问题回复“继续推进”，仅该有限范围执行一次；两组同E9/保存Adam1510步及全部动量、各2次实际step至1512，BN一次/step、8804调用/6VJP，父835.2秒/资源关闭。CPU全部6输出单位/330最终指标、64buffer提交映射、两完整推理权重复核通过，cold33和self40回归项与GPU完全一致。全身pose和jerk误差改善，但右臂pose、右手指活动和表情幅度退化，self表情重建也变差；依冻结容差0判LOCAL_REGRESSION_STOP。关闭8×0.125固定配方，不依范数重选系数、挑best、扩大/重跑/pilot/长训或默认晋升。两单位同片同seed重叠、作者自检，非独立泛化证明；旧Float32门0/2、正式quality NOT_EVALUATED及论文正文保持。转论文机制负证据/局限汇总。见[R019](records/2026-10-14-four-update-local-rollout-paired-trial.md)。

## 2026-10-14 D-236：真实Adam/B1执行链零更新验收完成，转明确4次更新局部对照

r3两组同E9/全部Adam1510步、312M动量值无损Double转换及相同模型/Adam/RNG起点；完整梯度、实际赋值clip0.5、图消耗后B1一次提交/恢复通过，5204调用/6VJP/更新0。64处buffer无损映射、17664样本与初始纯输出CPU作者复核，父650.6秒/CUDA4.91GiB、资源关闭。v1重复PE触发24MiB导出reserve/r2变量重复删除均FAIL保留；只有r3完整轮验收，不拼接。真实optimizer.step/峰值未测、质量NOT_EVALUATED/旧Float32门0/2保持。四次更新/20分钟独立协议已冻结但未启动，下一需明确开始同E9+Adam/LR/BN、原loss vs原+0.125完整rollout各2步局部干预；不再扩展梯度门，不自动pilot或长训。失败缺完整更新回执记UNKNOWN/null，不能默认0。见[R018](records/2026-10-14-real-paired-executor-adam-and-bn-validation.md)。

## 2026-10-14 D-235：隔离Float64候选与有限配对干预，接真实更新而不再扩展梯度门

原Float32已执行cold中original/前向/B1精确、weighted/total分别154961/154469超差；旧门0/2不等于两例均执行失败。E283/E284支持选Double做隔离候选，不改默认或解除旧门。真实库函数原CFM消费图/B1/B0→完整rollout/CPU单图总梯度，仅编译未跑；两组同E9/保存Adam/原LR0.0002/clip0.5，先cold后self各2更新，候选原8×0.125工程系数；两组成功更新后都提交B1一次，不能丢弃BN更新。原真实E9归档指标链173/157项CPU检查返回无改善，非候选质量通过。Adam常驻动量后账面4.90GiB投影非实测，保提议6GiB CUDA/8GiB RSS/1200固定预算，未做新物理预检。下一owned paired runner/真实Adam覆盖与峰值/B1提交/实际8804调用及末端筛查；准备不授权最多4次更新，更不等同五轮pilot或长训。见[R017](records/2026-10-14-precision-decision-and-local-paired-intervention.md)。

## 2026-10-14 D-234：原cold两fresh三门通过，关闭所选梯度诊断并回到论文质量对照

E284原cold60/no warm-history，两真实CFM/B1/释放图/B0→新eval图，original/weighted/total各552/156M原容差超差0，original逐位一致；106数组/61824样本和完整1.25GB weighted地图CPU作者复核。父1009.2秒/9602调用/树RSS6.927GiB，原状态/资源恢复、更新0。结合E283所选两单位2/2，但同Scott片同seed、非独立质量样本/全参考重算；旧Float32门0/2、训练NO_GO、质量NOT_EVALUATED。关闭本轮同类梯度扩展，下一先明确精度候选与Float32失败处置，固定完整rollout改动/配对baseline/短试训预算及纯输出姿态-连续性-幅度-手指-表情联合验收；训练另行明确开始。0.125仅工程值，不据范数/余弦选lambda或晋升Double默认，11VJP成本非训练步吞吐。见[R016](records/2026-10-14-original-two-fresh-branch-cold-reference.md)、[CPU后续设计](../logs/e284_original_two_fresh_branch_cold_reference_20261014/research_transition_plan_v1.json)。

## 2026-10-14 D-233：原自身历史完整两fresh路径三参数门通过，转原cold60

E283两次真实trainCFM/B1/释放训练图/B0后分别构建完整40+20新图；11VJP/10202调用，original逐位一致，weighted/total全部552/156M原容差超差0、最大7.64e-11。113数组/61824原值、全部B0/B1与完整1.25GB联合梯度地图CPU作者复核；其他完整参考图未导出或独立重算。原三地图20GiB主机预检在GPU前拒绝，源/拒绝记录保持；独立r2两内存地图/完整受限磁盘地图保持全坐标与容差，16GiB free/8GiB RSS新固定协议实测6.95GiB，父1021.5秒/资源关闭/更新0。下一仅原cold60/active0..3无warm-history的两fresh路径、9602模块调用/11VJP，原known0/20及反向600×20+200×0明确；执行器与预算尚未签发。新Double完整两分支所选单位1/2，旧Float320/2、质量NOT_EVALUATED、训练NO_GO，不由范数选新权重或改默认精度。[R015](records/2026-10-14-original-two-fresh-branch-self-history-reference.md)。

## 2026-10-14 D-232：真实原两分支组合路径通过，下一独立fresh全参数参考

原四窗实际trainCFM九目标/seed+1M/BN counter各1，记录完整B1、释放训练图、恢复B0及全部RNG/modes后构建原40+20 eval图；完整滚动输出/156M梯度digest复现E281。两个VJP/2801调用、原original+weighted total流式合成，三方向全552有限非零；42数组/13248梯度原值/完整8buffer与CPU原目标作者复核，父226秒/树RSS5.13GiB、资源关闭/更新0。下一self两fresh路径original/weighted/total三个完整参数门及B1/历史/输出，11VJP/10202调用。按实测投影963秒，三CPU地图3.75GB；保守树投影8.39GiB，建议新10GiB RSS/20GiB host free/既有1200固定时钟，未签发预算/额外GPU。原工程0.125不选新训练权重；旧Float32门0/2、质量NOT_EVALUATED、训练NO_GO，当前集成成本不替代fresh参考。[R014](records/2026-10-14-original-two-branch-self-history-combined-cost.md)。

## 2026-10-14 D-231：完整自身历史高精度参考通过，转原两分支集成缺口

E281真实40新提交+独立20历史/8实时loss同图9VJP/9200调用，全552参数/156M原容差超差0、最大7.64e-11；62数组/44160未加权原值和全部9次历史梯度作者复核，前向/联合digest复现E280、父922秒/7.22GiB树RSS，参数/buffer/modes/RNG恢复、资源关闭/更新0。新Double所选cold/self两单位2/2，是同片同seed两种单位，非独立质量样本或旧Float32门修复。下一原trainCFM VJP→记录B1→释放图/恢复B0→eval完整rollout，两fresh路径比较original_total/rollout_weighted/total/B1/输出历史；先实现一combined-only成本，不复用同图9VJP冒充完整准入。源码AST计数原9600/10200另CFM2，完整Double地图需流式存储与实测预算。仅交付来源绑定设计，未额外GPU/签发预算、未选权重或改变默认精度，旧门0/2、质量NOT_EVALUATED、训练NO_GO。[R013](records/2026-10-14-true-full-self-history-live-weighted-reference.md)。

## 2026-10-14 D-230：自身历史完整成本通过，转同图8分项全参数参考

原40新提交+独立20历史、8实时目标/1联合VJP实测通过，普通/checkpoint字节一致，552参数全有限非零；19数组/4416原值与CPU全目标、逐调用warm/内部历史所有权作者复核，父211秒/反向84秒、所属资源退出/更新0。两初始各200warm无grad，反向仅800active、内部历史fullgrad。下一9VJP/9200调用全参数原容差参考，实测投影约882秒；以E279真实7.22GiB峰值建议8GiB RSS/独立1200固定时钟及16GiB free预检，未签发运行预算。新Double cold参考通过/self仅成本，不覆盖原float32门0/2，不选新权重或开训。[R012](records/2026-10-14-real-full-self-history-live-objective-cost.md)。

## 2026-10-14 D-229：高精度完整冷四窗实时组合通过，转原自身历史单位

E279真新60帧/8原实时loss，联合1+分项8VJP按同序0.125 CPUdouble参考，全552/156M坐标原atol1e-6/rtol1e-4超差0、最大4.37e-11；两梯度非逐位相同。24数组/44160原始值同序参考和全指标作者复核，旧E278输出/联合digest逐位复现。8800真实调用/父902秒、树RSS7.22GiB；原句柄/Job/worker已退出，参数/buffer/modes/RNG恢复、更新0。旧900时钟构造先失败且未建GPU worker，独立1200 schema原生核验后新固定预算执行，原900与失败原件保持、未延长运行任务截止。新Double完整冷例通过仅1/2覆盖，自身历史未测、旧float32门0/2/质量NOT_EVALUATED/训练NO_GO。下一先原40提交+20历史成本1VJP/2800调用，两条初始路径各200无梯度warm、active1..4与GT30:70/history10:30严格保持；不自动启动自身历史9VJP或训练，不由范数/余弦选新权重。[R011](records/2026-10-14-true-full-cold-live-weighted-reference.md)。

## 2026-10-14 D-228：真实完整冷四窗成本通过，下一同图8分项全参数参考

E278已回到原新生成的完整60帧目标：普通/checkpoint输出和8实时标量逐位一致，一次联合反向全552参数有限非零，2400真实调用/父195秒/反向85秒；原状态/RNG/所属资源恢复，CPU全目标重算最大差5.82e-11。原0.125工程值不选新训练权重，8分项参数参考未测、原float32门0/2/训练NO_GO。下一先原cold完整9VJP/8800调用；实际成本投影876.86秒。两CPUdouble地图2.5GB加保守RSS峰约6.45GB，需新8GiB RSS/保持6GiB CUDA/16GiB free host预检及固定QPC预算，不盲沿用6GiB或自动self-history扩大。执行器/完整预算尚未签发。[R010](records/2026-10-14-real-full-cold-live-objective-cost.md)。

## 2026-10-14 D-227：原Double网络CFM和CUDA噪声边界通过，转真实四窗成本

E277原Scott active0..3与1..4两CFM批次，实际原config20/mix0.2/noise0.02及9loss/sem保持；552梯度普通/重算逐位一致，BN主counter1，整个Double/source-state和RNG/modes恢复。实际GPU5seed工厂前段和20history原值/梯度保持，70数组/17664原值限定作者复核、资源关闭/更新0。冻结prose24为fallback标签误记，实际GPU始终使用原绑定config20；原失败保留、限定review说明，未重复GPU。可以执行原冷60帧真实实时目标的一次VJP有界成本检查；不能把CFM门当原四窗组合门或训练准入。[R009](records/2026-10-14-original-double-cfm-and-cuda-boundary-preflight.md)。

## 2026-10-14 D-226：四窗CPU合同通过，GPU前先验证历史边界和真实Double CFM

E276核准原74GT/统计/10sem与E149音频条件，60/40+20真实目标支持及历史所有权通过。诊断适配器保持F32原随机draw，抽样后img无损提升Double以避免normalize前缀量化；五原seed CPU随机值/RNG及3840历史梯度保持，CUDA仍待验证。原音频为原生逐窗特征，重叠不逐位一致但来源相同，不当根因或改条件。下一轮先适配器CUDA实测和真实Double完整CFM/BN安全重放短预检，再实现新完整四窗轨迹/实时loss/全参数梯度执行器、签发所属资源固定预算。8800/9200调用和两例约39.8分钟仅线性投影、额外CFM/图内存未测；不得自动启动扩大任务。原失败保留，训练/默认精度/0.125工程系数不改，原准入0/2、质量NOT_EVALUATED、无模型/GPU/更新。[R008](records/2026-10-14-live-four-window-input-and-precision-contract.md)。

## 2026-10-14 D-225：固定8方向单窗排查完成，转完整实时目标合同

E275原8分项F32值无损cast64/同序0.125、真实RK4/50浮点边界，联合1+分项8参数VJP，全部552参数/156M坐标原描述容差0超差，最大3.64e-11。原前向/噪声/格点/时间特征逐字节复现，40数组/全部指标/44160原始参数梯度值同序参考和作者复核，资源关闭、更新0。当前固定归档方向精度/组合排查完成，不能据此通过原四活动窗实时loss+CFM门。原目标硬性要求cold60/self40+history20，下一项CPU核原四窗实时GT/CFM/buffer/noise_dtype/预算合同；不把30帧填充、重复或存档seed替代真实目标，不自动扩大GPU运行。0.125仍工程值，未选lambda/频率/质量阈值或改变训练精度，原门0/2/训练NO_GO。见[R007](records/2026-10-14-real-rk4-float64-weighted-combination.md)。

## 2026-10-14 D-224：精度效应延续到原真实RK4单窗，转原8方向组合

E274原sampler/噪声/50步格点及101实际时间特征保持，真实float64网络入口无损cast，正常/checkpoint完整输出字节相同；3VJP/1000调用，全部552参数小差量描述门0超差，残差8.888e-10，相对旧F32约1.619亿倍减少。22数组/所有指标/4416固定原值作者复核，实际dtype与原值statehash不变，资源关闭。证明单窗精度效应，未替代原四活动窗实时目标/CFM组合，也不当数学oracle或训练精度选型。下一项原8分项F32值无损cast64/同0.125系数的9VJP组合等价，CPU seed包及预算设计完成但未执行。原四窗0/2、默认/训练精度不改、训练NO_GO。见[R006](records/2026-10-14-real-rk4-float64-delta-control.md)。

## 2026-10-14 D-223：单场高精度证据成立，下一项回到原真实RK4单窗

E273真实E9单速度场同源输入/时间特征/seed，float32非加性残差0.1104204，float64为5.37157e-10，约2.056亿倍减少、描述超差0。仅将原无梯度F32时间特征无损cast到真实Linear权重dtype，原模型/公式未替代；两个dtype各5真实调用/3VJP，42数组/1104指标/8832固定原值作者审查，实际dtype状态和原值hash保持，资源关闭。支持单场精度影响，非数学oracle或完整RK4准入。下一项同一真实RK4/50单窗float64精确delta，保留原F32噪声/格点，仅真实速度模型浮点入口cast，先核图存储/1000调用预算，设计未执行。默认/训练精度与原门不改，原四窗0/2/训练NO_GO。见[R005](records/2026-10-14-single-real-field-precision-additivity.md)。

## 2026-10-14 D-222：精确seed delta不能解释大梯度差，保留非加性残差证据

E272原/新大梯度内容与全部旧差分指标精确复现；精确float32 delta实际回传范数4.27554e-5，大梯度差0.143931约3366倍，残差0.1439346、方向余弦-0.0732。当前实际float32回传非加性是测得的残差，不能把6点seed变化或数学条件数当充分解释，也未定位kernel或取得数学高精度oracle。本差量对象39145764超差不是旧组合门恶化；原门仍0/2/训练NO_GO，不选新容差/权重。3VJP/1000真实调用、9数组/1104指标/4416固定原值作者复核、资源关闭。下一项单真实速度场float32/float64对照先核dtype支持/固定时间特征桥接，仅设计未执行。见[R004](records/2026-10-14-real-rk4-exact-seed-delta-pullback.md)。

## 2026-10-14 D-221：外部求和精度不作为当前超差修复，转精确seed差量对照

E271原64226坐标/351张量超差及原联合/参考/8分项完整内容digest重现；CPU参数参考float64仍64227，新seed+高精度参考65027。两参考彼此0超差；seed只改变6值，两实际联合VJP仍22609参数坐标超差。整体差量/参考L2约3e-7不能替代原逐坐标门，也不按L2比例分配因果。保持网络/默认float32和门槛，下一项同窗原/新/精确delta三次真实VJP，设计/CPU seed包完成但未执行。10VJP/2400调用、模型/RNG恢复及资源关闭，更新0，原四窗0/2、训练NO_GO。见[R003](records/2026-10-14-real-rk4-seed-and-reference-precision-control.md)。

## 2026-10-14 D-220：固定终点梯度后的真实网络回传仍需精度控制

E270真实E9/原Scott首提交块完成9参数VJP/2200网络调用，普通/checkpoint输出逐位相同、全状态恢复；固定联合seed与八分项CPU float32参数参考仍64226坐标/351张量超原1e-6/1e-4门。保留数值负结果，完成计算不等于梯度准入；归档cotangent未在新输出处重算，也未完成原四活动窗。下一项同窗双seed/双参数参考精度控制需先核存储/10次VJP预算，仅设计。未改权重、门槛、默认或训练授权。见[R002](records/2026-10-14-real-rk4-fixed-cotangent-parameter-vjps.md)。

## 2026-10-14 D-219：区分局部高精度自洽、旧float32参考与真实网络反向

同一真实轨迹的共享算子分段完成；左前臂回传9项绝对和约282、净值0.026，相消倍率约1.09万。float64联合/分项梯度最大差9.1e-13，但对旧float32参考仍125坐标超原门；仅支持局部精度敏感性，不替代原滚动参数门或训练准入。 不把高精度自洽升格为原156M参数门PASS。下一项以自然提交块全通道固定cotangent做真实单窗反向，区分seed量化/网络合并；明确不是完整滚动损失。见[R001](records/2026-10-14-shared-geometry-gradient-and-precision-diagnosis.md)。


## 2026-10-13 D-218：先沿共享终点算子定位数值差异，保留原参数等价门

旧联合门失败范围已锁定weighted rollout：原CFM/输出/标量/B1/state通过。真实归档轨迹终点反向隔离：CPU11520坐标超原容差0，GPU1（frame23/LArm1/x）；原始叶梯度全量复算。差异已在网络参数反向之前出现，不能解释全部旧154961参数失败；原门不改、训练NO_GO。 近期CFM两例与原Scott四窗batch不同；BN修复不是旧B1通过时的失败解释。下一项全帧/全关节真实中间量切分，不放宽1e-6/1e-4或从梯度选择lambda。见[R107](records/2026-10-13-saved-trajectory-endpoint-gradient-isolation.md)。


## 2026-10-13 D-217：区分真实CFM等价、重算状态修复与完整滚动梯度准入

真实完整联合CFM冷/known20两例、普通/重算的552参数梯度均逐位一致；已修复复核执行器的BN重复更新，隔离重算buffer后主模型计数与普通图同为1。4个成功GPU worker状态/所属资源均恢复关闭，更新0；原完整滚动梯度门槛仍0/2，训练NO_GO。 不能把“梯度相同”写成“train BN状态相同”；安全重算已在执行器隔离临时buffer。固定顺序计时不作加速结论，cold前缀两weight零梯度符合输入契约。下一项桥接原组合器，原失败不覆盖。见[R106](records/2026-10-13-real-joint-cfm-gradients-and-bn-safe-replay.md)。


## 2026-10-13 D-216：补齐原训练输入后再复核完整网络梯度

固定train64窗的真实前缀/损失支持与归一化复核完成；原缓存语义等缺失字段已补齐，2176帧sem全非零、重建乘数1.1–2.0。GT前缀与自身历史、14帧监督与10帧提交的差距保留为假设，未证根因；网络梯度0/2、默认50/训练NO_GO。 不用零sem省略正式x0权重，不要求纯姿态目标对表达参数全部非零；真实配对必须固定RNG与BN/dropout模式及buffer起点。单次CFM工具检查不替代RK4梯度门槛。见[R105](records/2026-10-13-training-inference-contract-and-real-train-fields.md)。


## 2026-10-13 D-215：不以接缝平滑或val调参代替训练/推理契约检查

新val残余诊断与全部8组12秒骨架/原音频预览完成：原50首帧手臂GT差35.47°、各自首帧相对轨迹差44.37°；原50/分支手臂差仅0.90°。接缝邻域占25.42% jerk位置，原50手臂/手指能量占42.66%/35.73%；只作观察，未证根因，默认50/训练NO_GO。 原50和分支均有GT差异；这些量不替代自然度评分。先CPU核原E9目标/音频/归一化/冷前缀与已知20帧mask和梯度/buffer契约，再准备固定train来源的真实零更新检查。没有根因确认或训练准入，见[R104](records/2026-10-13-open-validation-residuals-and-previews.md)。

## 2026-10-13 D-214：成本/表情结果可保留，转残余动作质量诊断

新val第二种子复现：本轮采样减24.49%/parent case减21.10%；两种子合计采样减22.42%、全部表情逐位保持；合并手臂RMS+0.067%、手指jerk+1.243%。四片两种子固定顺序，默认50/训练NO_GO。 手臂RMS方向随种子翻转，不把原单种子略降当稳定改善；手臂幅度第一种子约59%、第二约90%、合并约76%，接缝/jerk代价保留。下一项CPU全样本时间/关节诊断与原骨架音频预览，不追加模型调参、val阈值或训练。见[R103](records/2026-10-13-open-validation-two-seed-replication.md)。

## 2026-10-13 D-213：保留分支候选并复现新val第二种子

新val真实对照完成：采样94.73→75.56秒（减少20.23%），parent case110.67→91.10秒（减少17.69%）；全部表情逐位保持，手臂/手指RMS约−0.087%/−0.223%，手指jerk代理+1.297%。四片一种子开发证据，默认50/训练NO_GO。 不把微小RMS改善或表情相同解释为动作质量达标；幅度约GT59%、手指jerk和冷启动单例回退保留。下一项同四片/候选/指标，seed244123相同顺序新原50基线后候选，检验种子稳健性，不作顺序因果或正式非劣结论。见[R102](records/2026-10-13-open-validation-branch-cost-quality.md)。

## 2026-10-13 D-212：固定新val bank，准备新原50与分支采样比较

开放val CPU条件包完成：四片64窗、16字段写盘逐位回读通过，原cache行与八项统计复核通过；独立SO3公式确认最大来源误差0.00000382°。约16.38MB、8.16秒、进程树约649MiB，所属资源回收；未运行模型评价，默认50/训练NO_GO。 下一轮必须新建val原50基线与交接，不拿E251 train replay代替；候选固定、自身历史/同随机流/无GT前缀或后处理，成本与全质量同时报告。当前仅CPU数据与设计，不宣称泛化/非劣或训练准入。见[R101](records/2026-10-13-open-validation-condition-bank.md)。

## 2026-10-13 D-211：按已冻结来源准备开放val CPU bank

开放val输入审查通过：52片/4609窗来源侧车与当前清单、构建日志一致；避开已知诊断与封存确认链所在整片，四说话人64窗和原BVH/表情/WAV对齐。104处旧源路径缺失保留，未伪造补齐；仅所选64窗等价、非独立测试，默认50/训练NO_GO。 四片只作开放开发评价，不声称独立测试；保留旧路径缺失与未穷尽暴露边界。下一项新CPU condition bank，不修改旧train bank/preparer或默认模型；本轮不运行GPU、梯度或训练。见[R100](records/2026-10-13-open-validation-input-alignment.md)。

## 2026-10-13 D-210：保留分支候选，转向开放val输入审查

第二种子反向顺序复现：采样101.17→76.20秒（减少24.68%），父进程case耗时116.94→92.06秒（减少21.28%）；两种子完整表情逐位保持，合并手臂误差+0.158%。默认50/训练NO_GO。 不由两次不同种子/顺序宣称偏差已消除或总体非劣。下一项先核对train/val来源、输入缓存身份、统计与时间对齐，再准备冻结开发评价；不读封存输出、不改默认或候选、不启动训练。见[R099](records/2026-10-13-branch-second-seed-replication.md)。

## 2026-10-13 D-209：保留分支候选，先反向顺序/第二种子复测

完整自身历史实测：表情50/姿态25候选采样76.93秒，原50步101.70秒，减少24.36%（1.322倍）；四片完整表情逐位相同，合并手臂误差+0.077%。单种子/固定顺序，默认50/训练NO_GO。 本次采样计入缓存，完整表达逐位保持，但姿态有增减、固定顺序单种子无置信区间。下一项seed244123候选→原50，补父进程case端点；不改候选、不改默认、不宣称正式非劣。见[R098](records/2026-10-13-branch-own-history-cost-quality.md)。

## 2026-10-13 D-208：以完整自身历史与独立成本评价分支候选

分支采样原型已实现：完整50/50路径逐位回放原求解器；表情50/姿态25候选保留四片完整表情输出，姿态分支200→100次。仅单窗验证，独立成本与自身历史链尚未测；默认50/训练NO_GO。 保留每个RK4实际阶段与额外终点表达评估；粗中点时间吸附明示，不用调用数代替速度。下一项原50与候选各在新进程中生成自身历史，不共享缓存，不用50历史当免费条件；先核对基线整链再评公平成本与逐片质量。见[R097](records/2026-10-13-expression50-gesture25-prototype.md)。

## 2026-10-13 D-207：围绕表情历史与单向条件路径审查分支计算预算

真实模态历史交换通过：所选窗口嘴/颌退化跟随表情历史，姿态历史对后续表情输出为逐位零影响；表情历史可影响姿态。400真实场调用、更新0，默认50/训练NO_GO。 混合历史仅作局部干预，不当部署方案；不将50步历史视为免费材料。下一项CPU审查保持表情精度、降低姿态计算的可行性，先核对分支时间点/计数和全50步回放；没有已实现候选，不宣称修复、加速或新颖性。见[R096](records/2026-10-13-modal-history-direction.md)。

## 2026-10-13 D-206：局部退化跟随历史，先拆分模态历史而不实施临时加步数策略

真实2×2历史交换通过：25步+50历史嘴/颌RMSE0.13283，50步+25历史仍0.16329；所选窗口退化主要跟随输入历史。600实际场调用、更新0，默认50/训练NO_GO。 不将50步历史当成免费的25步加速；本窗切回50步也未恢复。下一项固定25步，分开交换姿态/表情历史以检查模态作用与交互，仅提出，不运行。保留全四片与局部探索边界，正式非劣未准入、完整梯度0/2。见[R095](records/2026-10-13-local-cross-history.md)。

## 2026-10-13 D-205：保留例外，以历史交换区分步数与反馈

Solomon退化已定位：第90–99帧贡献31.60%嘴/颌净新增SSE，左右下唇/微笑四通道贡献93.87%；真实骨架和原音频12秒并排预览完成。默认50步、训练NO_GO。 定位是看过结果后的开发探索，不能据此裁掉通道、片段或修改门限。下一项为window7/seed144130的2×2历史交换，对角格先逐位复现；只提出设计，未签发运行协议。默认50步、完整梯度0/2与训练NO_GO保持。见[R094](records/2026-10-13-solomon-drift-preview.md)。

## 2026-10-13 D-204：25步作为效率候选，保留50步默认与完整逐片例外

完整自身历史对照已实测：25步比50步约快2.04–2.05倍；合并手臂误差+0.66%、嘴/颌误差+1.10%；Solomon单例嘴/颌+16.37%。保留50步默认，训练NO_GO。 完整链自身历史与每窗随机流已核验；不能从合并小变化宣称总体非劣。Solomon后续150帧嘴/颌+20.40%，下一项检查保存配对的差异扩散与可视预览，不筛掉例外或改容差。quality为开放开发集描述评价；完整梯度0/2、正式非劣门限未设。见[R093](records/2026-10-13-e9-self-history-quality.md)。

## 2026-10-13 D-203：采用当前E9单窗口实测成本，完整链质量另验

E250真实E9单窗口成本PASS：RK4/50 6.6927秒/200次forward，RK4/25 3.2518秒/100次forward；比值2.058；零更新、权重SHA不变、所属Job/Popen关闭通过。单次冷窗口，质量未评估、梯度0/2、训练NO_GO。 下一项冻结完整自身历史25/50链及姿态/表情保真、幅度和跳变评价，不以单窗口成本或有限输出判断质量非劣，不自动改默认推理。合并反向完整梯度旧失败和0/2不变。见[R092](records/2026-10-13-e9-cold-sampling-cost.md)。

## 2026-10-13 D-202：真实初始化及回收整体PASS

真实初始化及所属资源关闭整体PASS；outer 190.565秒，forward/更新0；encoder SHA不变，完整父回执无损保存。；保留原材料/SHA、240/270/2秒与文件上限。作者自检，independent_review=false；质量未评估、梯度0/2、训练NO_GO。见[R091](records/2026-10-13-parent-receipt-native-init.md)。

## 2026-10-13 D-201：无损父回执codec；真实加载与54/12通过

无损父回执codec；真实加载与54/12通过；保留原材料/SHA、240/270/2秒与文件上限。作者自检，independent_review=false；质量未评估、梯度0/2、训练NO_GO。见[R090](records/2026-10-13-parent-receipt-codec.md)。

## 2026-10-13 D-200：worker初始化和关闭通过；父回执发布整体FAIL

worker初始化和关闭通过；父回执发布整体FAIL；保留原材料/SHA、240/270/2秒与文件上限。作者自检，independent_review=false；质量未评估、梯度0/2、训练NO_GO。见[R089](records/2026-10-13-bounded-hash-native-init-r2.md)。

## 2026-10-13 D-199：启动前规范路径拒绝；无Native资源

启动前规范路径拒绝；无Native资源；保留原材料/SHA、240/270/2秒与文件上限。作者自检，independent_review=false；质量未评估、梯度0/2、训练NO_GO。见[R088](records/2026-10-13-bounded-hash-native-init.md)。

## 2026-10-13 D-198：轻量hash预算及句柄等待CPU接线PASS

轻量hash预算及句柄等待CPU接线PASS；保留原材料/SHA、240/270/2秒与文件上限。作者自检，independent_review=false；质量未评估、梯度0/2、训练NO_GO。见[R087](records/2026-10-13-bounded-hash-budget-r2.md)。

## 2026-10-13 D-197：原54中的旧fixture导入迁移遗漏；FAIL保留

原54中的旧fixture导入迁移遗漏；FAIL保留；保留原材料/SHA、240/270/2秒与文件上限。作者自检，independent_review=false；质量未评估、梯度0/2、训练NO_GO。见[R086](records/2026-10-13-bounded-hash-budget.md)。

## 2026-10-13 D-196：真实初始化负终态保持，压缩重复guard开销

E242实际完成GPU目标验证、Torch导入、encoder构造及E9 checkpoint读取，完整encoder hash未返回即触发原期限；不以构造返回冒称完整初始化。Job空/关闭，但原Popen关闭未通过；事后三个所属PID均无Win32_Process匹配，不补成原两秒窗口关闭PASS。同E9纯raw读取1.4202132s，与材料阶段48.69s范围不同，提示重复检查开销，非GPU速度比。下一项保deadline/STOP/RSS/CUDA cap，在入口和关键动作边界核完整身份，块/Tensor内部采用轻量预算检查；不改哈希/阈值/材料/240秒。本轮作者自检，quality未评估、梯度0/2、训练NO_GO。见[R085](records/2026-10-13-native-model-initialization-r2.md)。

## 2026-10-13 D-195：只修parent CLI实际初始化遗漏

E241接入真实Gate加载和parent role token取得，再调用run(token)。五实加载端及保留54/12 once通过，旧E240失败冻结；不再扩大模拟异常覆盖。见[R084](records/2026-10-13-parent-cli-handshake.md)。

## 2026-10-13 D-194：保存实际parent空令牌失败与CPU回收事实

E240已越过代码校验并创建Job/parent，但真实CLI缺Gate/令牌而拒绝；Job空、checked Job/Popen关闭保存。模型和GPU未进入，旧目录不重跑，下一项修实际入口。见[R083](records/2026-10-13-native-model-initialization.md)。

## 2026-10-13 D-193：真实正常加载优先，稳定代码内容比较

E239改16字段及exacttype递归常量，保原对象身份锚点。实际Gate和四actor验权返回，保留54/12与四reader暂存通过。仅工程准入，明确作者自检而非独立复核，原预算/NO_GO保持。见[R082](records/2026-10-13-stable-native-loaders.md)。


## 2026-10-12 D-192：保存同进程初始化的授权前失败，修复代码内容验权准备

E238将新增操作器和8项检查作为两份外置源码冻结，保留原E237 CPU80/Native76及H1206。八项合成生命周期控制各一次通过，观察0.6074435秒；唯一实际尝试在verify_cpu_archive回调内raw加载gate2后，顶层code的marshal字节比较拒绝，原Gate归档门尚未调用，pub/token/outer均0。finally原件capture一次，Native仍缺失，actual为FAILED_BOUND_NATIVE_INIT_OPERATOR_PRE_RESOURCE；不重试、不改已绑定源码或原预算。

单独标准库合成例子复现代码内容相等而执行后常量引用影响marshal字节，不能据此认为环境或模型失败。下一项以独立新源码/协议审计全链同类代码判据、核显式code字段和带类型递归常量，并保持原函数/globals/private registry身份锚点；补真正held loader的CPU检查后再有界实际验证。实际负结果与离线归档完成分开，旧archive不调用。quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO，完整50步reference和25/50成本仍待。见[R081](records/2026-10-12-native-init-operator.md)。

## 2026-10-12 D-191：接纳完整当前CPU准入及实际暂存，下一步零forward物理初始化

E237用独立新代际修复E236两处迁移遗漏：隔离AST夹具补全周期验权依赖，真实gate仍拒CPU token；reader按前代bound archive推导保全范围，核完整manifest与原raw/id5/docs，取消历史数量硬编码。54+IO12各一次全PASS/0失败错误跳过，12scope负例均确认真实verifier调用1；默认producer实际暂存及四current reader metadata闭环通过，121.6006929秒。另修STOP5原parent17 argv为当前parent19，无新物理STOP证据。

保留旧E236 FAIL/closed20/R079、H1164及正文；CPU PASS不等于runtime许可、GPU资源或模型初始化就绪。runtime profile仍fixture_only、execution_ready=false，actor_loader_compatible=false；下一项fresh物理运行时/DLL/NVML/材料预检、原预算零forward模型初始化及实际令牌/三角色/关闭恢复/所属资源停止。quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO，50步reference与25/50 GPU成本仍待。见[R080](records/2026-10-12-native-entry-wiring-r2.md)。

## 2026-10-12 D-190：保存当前入口CPU负结果，修正两处代际迁移遗漏

E236补齐九角色、私有绑定协议令牌、运行/归档分离及关闭恢复门；唯一完整54项为46PASS/8ERROR，IO12为7PASS/5ERROR，均0断言失败/跳过。八个主错误首先在当前bootstrap读取旧fixture缺失的sys.modules；五个IO错误首先在reader固定960历史文件与当前H1126不符。真实暂存和四reader未开始，不能将CLI exit0或静态source peer PASS解读为完整准入。

冻结当前源码和原件、保存FAILED终态，不在已消费namespace重跑。下一项独立新protocol补fixture的新验权环境，保持真实生产gate；reader依当前绑定保全原件及前轮归档关系验证范围，不伪造H960或继续写死新数量。完整重验两组后再实际暂存和四reader，最后原预算零forward模型初始化。GPU/模型/Torch/实际令牌0；quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO。见[R079](records/2026-10-12-native-entry-wiring.md)。

## 2026-10-12 D-189：接纳完整候选算法CPU接线，下一步接真正native入口

E235独立v2修正夹具dict/OrderedDict契约，原13项加新输入控制共14项从头一次执行全部通过；11份forward恢复、8拒绝及body0，正常终态、handle关闭和关闭异常分支已到达。两CPU进程/四句柄共享两秒清理34.3109ms；旧E234失败与R077保持，不能拼接旧9PASS。本轮仅held backend算法、generated loader叶与synthetic权限/设备/材料接口，非真实issuer或项目模型初始化。

下一步迁移必要九native角色及compiler/reader/producer证明图、真实令牌消费和关闭恢复回执门，不复制无关组件。旧源码ACTfalse/真实入口要求True及staged nativeauthfalse的当前阶段限制需要独立新入口设计，不能事后翻开关。E229 ACTfalse；quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO，完整50步reference与25/50 GPU成本仍待。见[R078](records/2026-10-12-guarded-backend-wiring-r2.md)。

## 2026-10-12 D-188：保存接线候选负结果，先修正真实state_dict夹具契约

E234新增backend18/loader19保护候选；13项新CPU控制一次为9PASS/1FAIL/3ERROR，夹具只认exact dict而真实Torch返回OrderedDict，正常终态与handle关闭控制未完成。生产哈希原本接受OrderedDict，不能记为生产backend故障。11份forward恢复、7次尝试及body0属于已到达的有限区间，不授完整正例。

失败后两进程exit231、Job空、四checked关闭在共享两秒内观察32.4132ms；整轮FAIL及physical_release=false保持，成功终态Job复核未运行。先独立v2修复并完整重验，不覆写失败、不拼接通过项，再推进新native图与真实issuer/fresh/material准入。当前actor仍选旧backend17/loader18，E229 ACTfalse；quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO。见[R077](records/2026-10-12-guarded-backend-wiring.md)。

## 2026-10-12 D-187：接纳平台回退与构造前拒绝的CPU证据，真实模型准入仍待

E233在独立新协议中临时禁止platform版本shell探测，保留原系统版本回退和函数精确恢复，设置、回读Job活动进程上限2。新8项导入控制与17项真实Torch CPU控制各执行一次、全部通过；21次拒绝，保护区间forward body0，18份forward guard回执完整恢复。保护区外8次CPU forward仅为恢复检查。两个声明进程及四句柄在同一两秒窗口内清理0.0357715秒，旧E232及R075失败原件保持。

该证据限定受控微型CPU fixture及观察到的进程/句柄，不证明完整DLL/ABI闭包、从未短暂创建第三PID或真实DiffSHEG全区间零forward。下一步在新loader/backend源码执行前接入保护、覆盖构造/state加载与失败清理，再核验真实issuer及有界模型初始化。E229 ACTfalse；完整50步reference、25/50 GPU成本和梯度0/2仍待，quality NOT_EVALUATED、训练NO_GO。见[R076](records/2026-10-12-preconstruction-forward-guard-r2.md)。

## 2026-10-12 D-186：保存框架导入额外进程拒绝，暂不接纳forward控制结果

E232独立guard与17项CPU控制源码完成静态复核；唯一现场发现worker派生cmd.exe及其conhost.exe后触发原两进程护栏。控制回执未产生，Torch导入完成与forward统计未知。四进程exit231、Job空及六checked关闭在同一两秒窗口内观察完成，耗时0.0266548秒；整体FAIL与physical_release_within_2s=false保留。

先定位辅助进程路径，在独立新协议完成17项实际控制，再把guard接到新loader/backend源码执行前并复核framework/真实issuer准入。E229 ACTfalse；完整50步reference、25/50 GPU成本、梯度0/2仍待，quality NOT_EVALUATED、训练NO_GO。见[R075](records/2026-10-12-preconstruction-forward-guard.md)。

## 2026-10-12 D-185：接纳新就绪绑定与CPU停止正例，模型/GPU准入保持待测

E231修复partial原生输出保存与READY后的descendant身份核验，12项新CPU控制各一次通过；独立detached策略现场正例通过，两指定Python进程就绪并在同一两秒窗口内exit231、Job空和四checked关闭，清理0.0025713秒。旧E230失败保持，E229 ACTfalse。

下一步补构造前全区间forward拒绝与framework/真实issuer准入，再做有界模型初始化；完整50步reference、25/50 GPU成本和梯度0/2仍待，quality NOT_EVALUATED、训练NO_GO。见[R074](records/2026-10-12-windows-runtime-preflight-r2.md)。

## 2026-10-12 D-184：保存真实Windows预检失败与两秒应急清理，暂不准入完整正例

E230独立Windows CPU现场预检一次执行后，在第二Job成员的映像判据拒绝，完整双Python就绪正例未完成；失败后两成员exit231、Job空及四checked关闭在同一两秒窗口内观测完成，耗时0.0027818秒。整体FAIL与physical_release_within_2s=false保留，E229 ACTfalse。

下一步先补失败API输出保存及ready声明后的descendant原生身份核验，再在独立新协议执行一次有界诊断；framework/构造前零forward覆盖、真实GPU成本与梯度0/2仍待，quality NOT_EVALUATED、训练NO_GO。见[R073](records/2026-10-12-windows-runtime-preflight.md)。

## 2026-10-12 D-183：完整CPU准入通过，staged协议与四reader元数据接通

E229在新命名空间完成50项完整CPU准入、12项producer IO与17项组件控制，各一次通过，共79项新控制；真实producer3完成staged协议及四个thin-reader元数据验证。ACTfalse，resource_ready=false。

下一步单独补Native activation与真实issuer、framework/DLL ABI准入审查，再执行原预算内零forward初始化正例；保900/240/外270秒与共享2秒cleanup。完整50步reference、25/50同条件GPU成本和两组梯度复核仍待；quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO，不自动启用GPU或训练。见[R072](records/2026-10-12-native-executor-admission.md)。


## 2026-10-12 D-182：原生执行器接线，保存首轮失败与独立七项修复

E228已接入canonical16/loader17、受控Job构造恢复和owner STOP；首轮79项CPU尝试中72通过、1失败、6错误。独立修复版7项诊断一次通过，原main50仍FAIL，不能拼接43+7或授予完整准入。

下一步先在新协议与命名空间完成独立完整CPU准入，再经审查执行有界零forward初始化正例；保原900/240/外270秒与共享2秒cleanup期限。之后仍待完整50步reference、25/50同条件GPU成本与两组梯度复核。quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO，不自动启用GPU或训练。见[R071](records/2026-10-12-native-executor-integration.md)。


## 2026-10-12 D-181：执行桥接组件落地，保原生发行与完整资源门

E227补齐CPU基线定位、owned Job构造恢复与原owner STOP组件；新39项CPU控制14/12/13分别一次通过。基线resolver已实现但未接冻结outer，四actor保持ACT=false与四处入口拒绝，原生handoff七项仍BLOCKED。

三个组件均source-prepared且未接冻结actor；Job首错/secondary与原异常对象一次恢复只获fake API控制证据，STOP未实际发行，未获物理释放认证。下一步在独立新canonical executor版本接入基线resolver、owned Job构造/一次回收与STOP发行/outer消费，保留原位fresh输入、STOP、cleanup和900/240/外270秒及共享两秒清理期限；完成新的完整原生协议与准入独审，再按明确授权执行零forward初始化正例。此后仍待完整50步reference、25/50同条件GPU成本和两组梯度复核，quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO。见[R070](records/2026-10-12-native-execution-bridge.md)。


## 2026-10-12 D-180：生成器和完整草案已落地，保原位原生fresh门

E226当前15/loader16生成器已实现并产完整非授权flat协议，50项当前源码CPU准入控制与12项producer IO控制分别一次通过；真实runtime8、stdlib shell源和NVML文件raw已采集，16材料仅stat；四读取器实IO重核接受，Native/GPU仍关闭。

producerReady=true限生成函数实装和CPU返回；六现场声明不替代NVML、完整材料raw、GetSystemDirectoryW、ABI和注册token。CPU50与IO12分别once，历史case不作fresh；ACT/capability/native执行仍关闭。下一步对完整staged flat协议与真实CPU预检、源闭包、STOP/cleanup和独立一次发行门进行原生准入独审，再按原预算进行明确授权的零forward原生正例；当前ACT=false，不自动启动Native/GPU。实际GetSystemDirectoryW、NVML目标查询/关闭、完整材料raw捕获与复核、framework/DLL ABI及原240秒初始化门仍须原位执行。之后仍待50步reference、25/50同条件GPU成本与两组梯度复核，quality NOT_EVALUATED、完整梯度0/2、训练NO_GO。见[R069](records/2026-10-12-native-protocol-producer.md)。

## 2026-10-12 D-179：读取器适配完成，完整native验收仍待

E225 R2三个native读取器及registration重核已接当前14/loader15 metadata adapter，新32项source-bound CPU控制一次通过；当前Native50未完成、producer/resource_ready/can_launch均false，70项当轮输入与118份历史源码分离。

当前32 typed raw proof正常返回metadata，旧50/42不作fresh；cold source/证据重核和原始错误保留。独立ACT关闭、私有cap注册及全部现场fresh门保留；producer/fullNative50/ABI未就绪，当前默认不变。下一步只补新代际完整native验收协议的生产器与当轮完整50控制闭包、真实runtime/shell/DLL/target/material输入fresh绑定及独审；本轮32读取器控制不替代该50，也不发行live capability。原预算900/240/外270秒和2秒清理保持；完成准入与明确授权后才可另行执行零forward原生正例，不自动启动native或GPU。之后仍待完整50步reference、25/50同条件GPU成本与两组梯度，quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。见[R068](records/2026-10-12-native-reader-adapters.md)。

## 2026-10-12 D-178：当前定义与50 CPU proof进入定向actor适配审查

E224 R2收口当前源码导出的新native准入definition与50项fresh CPU proof；prepared且可进入定向actor适配审查，当前actor_loader_compatible=false、can_launch=false，118冻结源/748历史保护。

当前具名50与源码/raw严格绑定，旧50/28/42不作current fresh；正向prepared与ready_for_targeted_actor_adapter_review不是原生授权。现有actor仍不兼容新schema，三处适配与shell/DLL/runtime/material全部fresh门必须另审，当前默认和activation保持。仅推进bootstrap.load、outer.check_sources与outer.run三个适配点的受控源码接线和独审，保留registration前重核及原shell/DLL/runtime/material全部fresh门，另绑定尚未表示的真实输入和完整source/调用闭包。新definition与50 CPU proof尚不是可执行完整native协议；原生能力发行、实际完整原预算零forward正例需下一阶段独立验收，不自动启动native或GPU。之后仍待完整50步reference、25/50同条件GPU成本与两组梯度；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。见[R067](records/2026-10-12-current-native-protocol.md)。

## 2026-10-12 D-177：故障恢复候选仍限合成CPU证据

E223九canonical候选完成故障恢复与前置禁启动接线，新28项合成CPU控制一次通过；E222旧50 raw准备witness核验仍can_launch=false，112冻结源/704历史保护；未发行native协议、未改变默认执行链。

原首因独立保存，fallible ledger不截断清理；timing unknown不得complete，outer首clock纳入resource try；当前shared witness只准备元数据、始终拒绝native权。旧8+42/63与schema仍不兼容，本轮28不替代完整native当轮准入。仍需针对九canonical v12/loader13另立完整native准入协议与当轮source-bound控制闭包，明确legacy8+42、旧63声明、schema/执行scope与native能力发行条件；旧E22250准备证据和本轮28故障控均不能自行授原生权。完成独审后才可另行授权原240/900/外270秒、零forward的完整native正例，不自动启动native或GPU。随后仍待完整50步reference、25/50同条件GPU成本和两组梯度；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。见[R066](records/2026-10-12-native-recovery.md)。

## 2026-10-12 D-176：新50项CPU准备通过仍禁止原生启动

E222新50项source-bound CPU准备控制一次通过，fresh50/retained0；共享prelaunch元数据校验成功仍can_launch=false，66项静态import源与8个原生阻塞已记录，100冻结源/680历史保护；九canonical+guard原件保持。

旧42仅历史；raw marker/peer/protocol/headers/stdout逐项严格接合，成功仍can_launch=false。9canonical核心不改，原生8阻塞必须在新版本与新protocol中收口；不以CPU控制完整代替live调用闭包。先以新版本修复worker记账可打断清理、parent终态计时健康缺门及outer首QPC在资源try前的失败收尾，把共享prelaunch verifier接在任何NativeQPC/Job/Popen前并完成源码独审和有界CPU控制闭包。随后另立原240/900/外270秒、零forward的完整native验收协议；本轮不启动native/GPU，不自动激活或延长预算。真实模型初始化正例、完整50步reference、25/50同条件GPU成本及两组梯度仍待；质量NOT_EVALUATED、正式margin NOT_SET、完整梯度0/2、训练NO_GO。见[R065](records/2026-10-12-native-admission-plan.md)。

## 2026-10-12 D-175：完整guard候选限源码与合成CPU接线证据

E221 R2只修正测试canonical import版本归一化，原九canonical+计时库10件核心保持；新8项CPU控制一次通过，native入口staging disabled、reserved native namespace未创建；97冻结源/658历史保护。

九canonical版本迁移保留旧原件与原计算/门；19stage诊断不加entry.sample、不改QPC期限、不加父子inclusive。ledger secondary不遮原execution/cleanup首因，diagnostic故障不重试或省略原操作。source wired不代表native已启用，现有执行链保持原样，不以CPU8项替代native50项准入。针对九canonical新候选重新制定完整native验收协议与control调用闭包，不能用本轮CPU8项替代历史native50项准入；经新协议独审后才有界执行原240/900及外270秒预算内零forward完整guard正例，不自动启动native或GPU。随后仍需完整50步reference、25/50同条件GPU成本及两组梯度复核；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。见[R064](records/2026-10-12-full-guard-wiring-r2.md)。

## 2026-10-12 D-174：完整guard候选限源码与合成CPU接线证据

E221九canonical迁移和19阶段计时/原清理shield候选接线；CPU8项一次运行7ok/1FAIL，native入口staging disabled、reserved native namespace未创建；95冻结源/626历史保护。

九canonical版本迁移保留旧原件与原计算/门；19stage诊断不加entry.sample、不改QPC期限、不加父子inclusive。ledger secondary不遮原execution/cleanup首因，diagnostic故障不重试或省略原操作。source wired不代表native已启用，现有执行链保持原样，不以CPU8项替代native50项准入。先在独立R2新test修正canonical版本归一化比较，重新冻结新CPU协议并单次执行8项控制，不能编辑或重跑本轮V1冻结原件；通过新CPU复核后针对九canonical候选重新制定完整native验收协议与control调用闭包，CPU8项不能替代历史native50项准入；经新协议独审后才有界执行原240/900及外270秒预算内零forward完整guard正例，不自动启动native或GPU。随后仍需完整50步reference、25/50同条件GPU成本及两组梯度复核；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。见[R063](records/2026-10-12-full-guard-wiring.md)。

## 2026-10-12 D-173：EMPTY Job清理诊断限定在独立组件范围

E220新8项CPU控制一次通过，一次真实EMPTY Job组件诊断通过；同一个新EMPTY Job的hard_stop、完整空成员query与checked CloseHandle已观察；scripted clock和ledger fault保持原首因/secondary。83冻结源/602历史保护。

ledger候选保持原函数一次调用和共享两秒horizon，脚本clock原故障/ledger secondary均保留；critical诊断故障不阻清理，但不算完整诊断。checked empty Job不能替代Popen/debug/worker释放，两个inclusive区间不相加、不投影fullguard成本。模型九canonical链尚未整体迁移，现有执行链保持原样，候选未自动采用。继续准备完整原生guard分项接线的新版本与调用闭包审计；本轮只有EMPTY Job显式组件，九canonical强绑定链尚未整体迁移，Popen、真实debug/PI释放和worker资源停止仍需独立证据。原240秒内真实模型初始化、完整50步reference、25/50同条件成本及两组完整梯度复核仍待GPU零更新实测。保持CPU基线serial V1+export V2和现有执行链；不自动启动模型/GPU、不延长原期限、不开长训。见[R062](records/2026-10-12-native-cleanup-component.md)。

## 2026-10-12 D-172：完整guard协议与清理记账候选保持未接线

E219完成完整guard的source/STOP/timing协议与ledger候选合成证据：新8控和一次8case源绑定合成协议通过；22源码锚点、19分项计时定义；monitor5/hash1是静态调用图，逻辑ticks和fake close不代表真实耗时或物理释放；79源/576历史保护。

保留原检查顺序、typed STOP、240/900/270秒层级、首因和共享两秒清理；原parent ledger异常可能中断cleanup，新shield仅隔离该回调异常为secondary，原清理函数仍一次调用，真实资源释放尚未评价。monitor5/hash1只是静态调用图，逻辑ticks不是native样本；19计时计划围绕现有调用端点，不增加QPC/fullgate，父子span不相加，未知端点与已返回facts分开保存。本轮CPU基线serial V1+export V2保留，现有执行链保持原样、未采用shield。准备真实原生fullguard分项接线的源码审计与新版本，端点只围绕现有调用，保留原QPC期限、STOP、fresh观察、首因和完整资源否决；清理ledger shield仅为未接线候选，需要独立原生与资源停止复核。后续真实GPU零更新仍需原240秒内初始化正例、完整50步reference、25/50同条件成本及两组梯度复核。本轮不自动启动native/GPU、不延长期限、不开长训。见[R061](records/2026-10-12-full-guard-protocol.md)。

## 2026-10-12 D-171：按串行组合全部样本均值否决自动采用export候选

E218新6项CPU控制一次通过，一次384项串行CPU ABBA诊断通过；identity_control 32完整块，candidate均值变化-0.49%；export_pair 32完整块，candidate均值变化-6.02%；combined_serial_proxy 32完整块，candidate均值变化0.56%。变化=(candidate/baseline−1)×100%，正值较慢；两variant同serial identity，v3未采用。75冻结源/554历史保护。

export_pair局部均值改善，但combined_serial_proxy均值未改善，因此拒绝当前采用v3，本轮基线保留serial identity V1+export V2，现有执行链保持原样。中位数或多数块更快不能替代全部样本均值，较慢尾部和原始观察均保留；不按identity_control噪声扣减差值，不把局部改善写成整体获胜。

每scope/variant声明64项、按同block ABBA两侧均值派生，完整块和全部较慢样本保留；identity_control只是噪声观察，不事后扣减或校正；不同scope不相加，不直接比较E217区间。返回facts校验含在本轮计时中；本轮serial V1+export V2基线保留，现有执行链不改，v3未采用，不接native/GPU，不从中位数或多数块推断整体收益。停止同目录微基准迭代，转入完整guard的source/调用闭包、STOP与计时分项协议准备；保持现有执行链和全部fresh读/否决，本轮serial V1+export V2基线保留，候选v3未采用。原240秒期限内真实初始化正例、完整50步reference、25/50同条件成本及两组完整梯度复核仍待后续独立GPU零更新实测。本轮不追加native尝试、不延长预算、不开启训练。见[R060](records/2026-10-12-serial-export-pair.md)。

## 2026-10-12 D-170：按CPU分项保留串行identity，隔离验证export字符串候选

E217 R2新8项CPU控制一次通过，一次384项CPU ABBA诊断通过；identity 32完整块，candidate均值变化8.97%；export_pair 32完整块，candidate均值变化-7.13%；combined_proxy 32完整块，candidate均值变化0.94%。变化=(candidate/baseline−1)×100%，正值较慢；候选未采用，跨file读取顺序和串行fail-fast均不等价。73冻结源/526历史保护。

本机保存完整配对显示identity均值变化8.97%、combined_proxy变化0.94%，并行identity较慢、组合未见均值收益，因此不推进该并行identity候选。export_pair变化-7.13%，只支持将字符串路径候选与保留的串行identity/原fail-fast放入隔离新协议验证；当前任何候选均未采用，不声称统计显著或GPU/完整guard收益。

按同block ABBA两侧均值统计，每variant/scope声明64项，全部已返回样本和完整块均保存，失败缺失不补、不删失利样本。ThreadPool4保file内部两fresh读、directory/batch屏障；已返回任务drain后选logical首因，submit登记/聚合异常保unknown并poison待关闭，跨file顺序/串行fail-fast不等价。export v3保原读序/否决、pending和Path seen语义。候选未采用、不接native/GPU链，不能把局部较快扩写为完整gate收益。依据本机分项不推进并行identity：保留serial identity和原fail-fast/目录屏障，仅将export字符串路径候选放入隔离新协议，验证其新鲜读序、否决/失败首因及与串行identity的组合成本；候选当前仍未采用。先收敛检查成本与接线证据，再取得原240秒期限内真实初始化正例，随后准备完整50步reference、25/50同条件成本及两组完整梯度复核。本轮不追加native尝试、不延长预算、不凭CPU局部收益开启训练。见[R059](records/2026-10-12-metadata-thread-pair.md)。

## 2026-10-12 D-169：保存CPU字节库存及metadata成本，继续收敛真实检查前提

E216新6项CPU控制一次通过，一次完整encoder CPU字节哈希与192项元数据观察通过；encoder声明tensor refs=560、唯一storage字节=629086160、实际selected读取字节=629086160、原字节约定hash一致=true；CPU callback=8962。Fake byte view不是真实Torch tensor或native/GPU检查；66冻结源/490历史保护。

仅解读四GLOBAL/PROTO2符号，不执行pickle目标或按成员选读/解码optimizer存储；计时外仍对全部checkpoint原字节复核SHA。byte view保原字节约定和别名逐view操作。每回调counter只做CPU期限，无真实native/模型/梯度权威。proxy不乘算为现场耗时/下界，原E215期限FAIL保持。针对保存的当前身份/目录检查成本收敛Python实现和检查结构，保留所有新鲜观察、原否决及240秒初始化期限；再冻结独立新协议取得真实初始化正例，随后准备完整50步reference、25/50同条件成本及两组完整梯度复核。本轮不重复原生尝试、不提高期限，不凭CPU proxy结果开启训练。见[R058](records/2026-10-12-checkpoint-cpu-decomposition.md)。

## 2026-10-12 D-168：接入目录v2及四个新观察，保持原预算与唯一实际结果

E215九canonical接入目录v2与四个后迁移观察；CPU新8+保存42=50通过。唯一原预算初始化outer241.329秒，一次原预算初始化失败，首因和partial观察保持。模型初始化=unknown，实际forward=unknown；两Job空/checked关闭=true、两Popen物理关闭=true。63当前源/448历史保护；成本与完整梯度仍待。

保留原新鲜元数据观察和原操作/门，两次完整state_hash不复用；四个已使用旧phase独立时间被替换，不作瞬时观测等价或GPU收益结论。依据保存的checkpoint_encoder_hash BEFORE边界与原首因，分解该操作及前后完整资源门的CPU成本，保留全部新鲜文件/进程/QPC/STOP/Job/RSS否决和原240秒期限，再冻结新协议取得初始化正例；没有AFTER的阶段不记为哈希完成，不自动重跑本轮。质量NOT_EVALUATED/完整梯度0/2/训练NO_GO。见[R057](records/2026-10-12-observed-model-init.md)。

## 2026-10-12 D-167：保存元数据配对结果，候选继续未接执行链

E214新增6项CPU控制通过，一次ABBA配对诊断通过，保存256项观察。identity均值变化2.24%，候选更快26/32块；export_pair均值变化14.66%，候选更快32/32块。保留新鲜元数据读取与拒绝顺序，候选未接执行链；完整原生门与GPU成本未测。

同组件块回执相同且新鲜调用保留；性能数字限当前归档/CPU/普通路径环境，不自动接线。按本轮证据决定候选取舍，再用新canonical版本接入4个后迁移观察阶段，复核原240秒初始化；不凭本次CPU比例延长期限或宣称GPU收益。质量NOT_EVALUATED/全梯度0/2/训练NO_GO。见[R056](records/2026-10-12-metadata-pair-cpu.md)。

## 2026-10-12 D-166：接受CPU分项定位，phase计划保持未接线

E213新增6项CPU控制通过，一次CPU分项计时通过；保存320项观察。最大独立分项为61源码+8运行时身份，其均值5.572ms。本轮只测当前local时钟、61源/8runtime身份、self进程和E212归档目录；完整原worker门与GPU成本未测。4个后迁移phase槽位候选已验证但未接线；E212的期限FAIL和模型/forward/CUDA终态未知保持。

最短完整门额外singleton budget产生第三clock及第二export，分项组合不是完整门。四个已使用phase槽位让位且旧独立耗时丢失，操作/原检查/两哈希均保持；须新canonical协议才能执行。按本轮最大独立分项设计保全部新鲜观察和拒绝条件的CPU优化配对；再迁移九个canonical文件接通后迁移phase，取得原240秒初始化正例。质量NOT_EVALUATED/全梯度0/2/训练NO_GO。见[R055](records/2026-10-12-hash-resource-cpu.md)。

## 2026-10-12 D-165：接受哈希回调收束与分段观察，保留唯一实际结果

E212哈希回调完整native检查3→1及精确分段已接通；CPU新6+保存36=42通过。唯一初始化outer241.229秒，原预算初始化仍FAIL，模型成功正例未取得；checkpoint内容哈希AFTER记录=true、strict装载BEFORE记录=true、CUDA迁移BEFORE记录=true。模型初始化=unknown，实际forward=unknown；原期限11次held Wait和两Job/Popen关闭保存，61当前源/357历史保护。补GPU迁移后置门、loaded-model state_hash及终核的分段观察，并对剩余完整资源检查做有界CPU分项计时；保留原否决后，再冻结新协议取得原预算初始化正例。

哈希字节及全部操作边界保留，每回调完整native gate3→1，独立观测减少不视为瞬时等价；外层门/原预算/严格加载保持。旧FAIL/未知不回填，61当前源和357历史保护保持。quality NOT_EVALUATED/完整梯度0/2/训练NO_GO。见[R054](records/2026-10-12-hash-guard-model-init.md)。

## 2026-10-12 D-164：接受真实COMSPEC严格准入，保留编码器装载期限FAIL

E211显式COMSPEC两处env绑定及bootstrap实际检查已实测，原严格CMD/CONHOST准入通过；CPU新3+saved33=36。Torch导入4.629秒、checkpoint读取返回；encoder_state_load始于131.403秒，无AFTER，原240秒期限FAIL（outer241.073秒），模型/forward/CUDA终态未知。同原期限9次held Wait及两Job/Popen关闭保存；61当前源、128历史源/318保护。下一项状态装载有界CPU分段诊断，初始化正例与科学主线仍待。

封闭环境补COMSPEC，不放宽原角色或增加预算。单次源码闭包61保原128源为历史raw，318件保持；CPU通过不覆盖native FAIL。先沿装载链做有界CPU子阶段诊断，实际成本因果未测，不自动重跑E211。quality NOT_EVALUATED/完整梯度0/2/训练NO_GO。见[R053](records/2026-10-12-comspec-model-init.md)。

## 2026-10-12 D-163：接受材料阶段与有界等待实测，保留CMD前缀FAIL

E210一次真实初始化155.636秒FAIL，首因精确cmd.exe /c "ver"的basename前缀被绝对路径规则拒绝；model raw阶段27.421秒（E208 123.537秒），Torch导入剩余87.412秒，模型/forward/CUDA终态未知。原期限held Wait258→258→0及终核0保存，两Job空/checked关闭、两Popen物理关闭；整体FAIL保持。新CPU1+saved32=33，128源/281保护；下一项saved seq156 CPU复放，初始化正例仍待。

同原预算实测不等于初始化成功。先保留真实seq156/UTF16及原System32 image、Job/parent/birth，再有界CPU复放并核对显式COMSPEC绑定是否能保留严格argv0；不以basename代替native image权限，不自动重跑本轮。quality NOT_EVALUATED/完整梯度0/2/训练NO_GO。见[R052](records/2026-10-12-repaired-model-init.md)。

## 2026-10-12 D-162：接受最小raw门去重与有界退出等待，CPU PASS不授权原生

E209保留全部raw读取/哈希和逐回调完整native门，将第三轮内部重复门5次降为1次，外层模型能力/资源门保留；pump v2补原两期限内分片等待与失败Wait调用账。12新CPU控一次PASS加20保存关联；未执行native/GPU/Torch/模型，E208期限FAIL和failedWait值unknown保留。118源/250保护，下一项新协议原240秒初始化正例，再接完整50 reference、25/50比较与梯度主线。

不削减原材料SHA/身份/原native门，不扩大240秒或清理2秒；本协议CPU_REPAIR_ONLY，入口明确拒绝真实Job。实际改善需新原生实测，quality NOT_EVALUATED/完整梯度0/2/训练NO_GO。见[R051](records/2026-10-12-model-init-repair.md)。

## 2026-10-12 D-161：接受当前原Job事件门与期限失败证据，先补开销和PI等待

12新控及当前ROOT CREATE/EXIT验证不能覆盖期限FAIL、debug PI即时等待FAIL及worker终态缺失；材料223.889秒使Torch导入仅剩1.053秒，不推断模型/CUDA/forward成功。

下一项CPU有界检查开销定位与同原2秒PI等待/失败调用账；原件/冻结源码不改、期限不续、目标不自动重跑；quality NOT_EVALUATED/fullgrad0/2/训练NO_GO。见[R050](records/2026-10-12-debug-model-init.md)。

## 2026-10-12 D-160：接受事件级角色组件与保存复核，实际入口仍需当前事件泵

E207纯账本新8控一次PASS、保存209组pre/post事件一次PASS，三角色出生/父关系/原Job/Continue/EXIT关闭配对完整；保留原root exit2、MemoryError和E206整体FAIL。unknown/partial/PID复用/额外参数、未出现CREATE的成员及新孤儿拒绝；已验证conhost可以在cmd退出后收尾。源审14项PASS，三新源72,481B和190项raw/五identity保护；不认证历史cmd/conhost映像字节，profile/raw事件来源由外部保全，公开账本不能发权限。

旧canonical parent及bootstrap仍单worker轮询门，缺少当前启动的CREATE暂停身份核对。接完整生命周期必须迁移原Job事件泵和bootstrap/parent/worker/driver/admission/monitor/target/backend/source loader，不能把保存PID、basename白名单或一次快照用于当前准入。E206另建1GiB DebugRuntime不能代替原4GiB Job；cleanup保持原共享期限/句柄及停止路径，不加正常权限门。完成接线及新控制/独审后使用原240秒/4GiB/0 field初始化预算，再接完整50 reference与25/50同条件主线；总900秒/10,000 field/2GiB CUDA/8GiB host/32MiB不扩大。本轮新native/Torch/model/update0，quality NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整梯度0/2、训练NO_GO保持。见[组件、保存事实与接线图](records/2026-10-12-native-process-role-ledger.md)。

## 2026-10-12 D-159：接受失败证据与原生退出关联，下一项接严格角色策略

E206原7控制方法一次全ok，root CRLF汇总误FAIL原件及已冻结v2保持；driver3新namespace仅离线证明原方法、0重跑。唯一新导入4.210秒MemoryError/整体FAIL，正常失败done与8截断栈已保存；30次class9历史commit峰1024.020MiB，顺序RSS合计峰358.699MiB，current及OOM唯一原因未证。三组native出生/EXIT、同PI exit2/signaled、Job空及owned物理关闭通过，未强制终止；最终journal显式close仍未知。接受诊断事实，不追认E205/E204成功、成员身份或原因，不把原件复核PASS改写为导入PASS。

下一项为新canonical初始化入口的严格角色策略：按原birth/image/parent/所属Job关联Python→cmd版本查询→conhost，未知成员拒绝，不使用固定PID或audit意图替代native身份。先native-free控制和独立源评审，再使用原模型初始化240秒/4GiB/0 field预算取得正例，随后完整50 reference及25/50同条件主线。CPU诊断1GiB与原模型4GiB是不同协议；不修改已消费协议、不继续重试本次导入、不启动训练。正式正文保持，quality NOT_EVALUATED、旧VJP FAIL/完整梯度0/2/formal NOT_SET/训练NO_GO。见[失败证据与下一项](records/2026-10-12-torch-import-failure-evidence.md)。

## 2026-10-12 D-158：接受默认导入子链现场事实，先补异常/commit与退出终态
E205四新源冻结、3新CPU控制一次PASS，唯一原生导入4.745秒整体FAIL。本轮Python→cmd版本查询→conhost的原出生、映像、parent和Job与三组EXIT关联，两个子exit0，210事件均Continue一次；worker记录一次MemoryError/无导入返回/done缺失。一次原Job清理强制后Job空、owned物理句柄关闭，但原PI signaled复核FAIL及具体Wait返回未保存；低RSS不证明Job1GiBcommit致错。接受本轮进程事实和执行器缺口，不能倒推E204未知成员/根因。下一项只准备新CPU版本：保存有界异常栈/commit和失败出版证据、用原共享清理剩余期限等待退出并保每次API返回，审核精确角色/出生/映像/parent/Job策略，未知成员继续拒绝；不改冻结E205或既有运行时、不重试或增加原预算。随后新诊断闭合后才取得240秒/4GiB/0 field初始化正例，再接完整50 reference与25/50主线。正式正文不变，无新质量/GPU速度/梯度主张，旧VJP FAIL/完整梯度0/2/formal NOT_SET/训练NO_GO保持。见[现场事实与下一项](records/2026-10-12-torch-import-cpu-processes.md)。

## 2026-10-12 D-157：接受原生接线与新阻塞定位，先解决CPU导入成员约束
E204九模块canonical接线完成，六新控制一次PASS加20保存关联；93源/8运行时/6,909历史与正文保持。唯一parent/worker在195.786秒触发单worker成员子集门FAIL，发生于Torch导入阶段、未到240秒期限；16阶段确认两轮完整材料81.494秒、bank返回、额外model材料99.975秒及NVML callback返回。两Job/Popen checked关闭，worker终态/model/forward/QUERY和完整NVML API仍未知，合同0 field不补未知实际计数。只读源码发现冷platform.system→win32_ver→版本查询shell可达，但当次成员PID/映像未保存，不能定因。接受接线和该阻塞定位，下一项有界CPU记录真实导入成员/出生/映像/argv/退出及独立运行时方案；不改.venv、私有cache或放行未知成员，不重试E204或扩预算。仍需fresh240秒初始化/owned cleanup正例，随后完整50 reference及25/50同条件主线；质量NOT_EVALUATED、formal NOT_SET、旧梯度FAIL/完整0/2与训练NO_GO保持。见[实际终态与下一步](records/2026-10-12-guard-fastpath-model-init.md)。+
## 2026-10-12 D-156：接受候选CPU成本下降，下一项进入九模块canonical接线
E203实现不可变声明计划、同原query handle父PID/完整进程观察及目录组合。22新控一次PASS，四范围各64组共256原始配对匹配，三项组合25.429→11.003ms、累计下降56.73%；进程观察5.352→0.146ms，原出生/活动检查加强为四处，未缓存实际值。117源/8运行时/6,889原始历史及正文保持，256显式query checked Close；旧原生FAIL和unknown保持。接受候选可进入新初始化链准备，不能推广为GPU提速或240秒初始化保证。下一项同步迁移bootstrap/parent/worker/admission/monitor/target/loader/backend/driver九canonical版本；QPC/STOP/Job/源与材料完整raw/原预算保留，不续TTL、不拼旧registry、源闭包仍≤128/16MiB。先fresh240秒/4GiB/0 field初始化与owned cleanup，再接完整50 reference及25/50比较；不重复本轮CPU探针，不扩E199停止支线，质量NOT_EVALUATED/旧梯度FAIL完整0/2/训练NO_GO保持。见[实际CPU结果及接线图](records/2026-10-12-guard-fastpath-cpu.md)。

## 2026-10-11 D-155：接受CPU分项定位，优先优化fresh父进程ID及身份/目录开销
E202的16新控制一次PASS，唯一CPU诊断5.420秒。原16材料两完整read/SHA/inode共2.974秒，每轮1,894,986,768字节/1821块/3790与3789回调。64轮identity平均10.7227ms、当前归档目录8.2032ms、self进程6.1396ms其中ppid96.8889%；64组交替目录候选同字节配对0.5001679→0.1603003秒，下降67.9507%，尚未接生产。当前cache/self/归档目录及CPU小回调不等于E201原guard，不能补原初始化或科学加速；110源/6,868历史、原FAIL和正文保持。下一项针对fresh父进程ID、完整身份遍历及候选目录policy做新实现/控制/原生接线审核，保持原每块检查、SHA/inode、出生/PID/argv/RSS/Job/QPC/STOP/预算，不跨轮缓存文件或Process值；静态路径计划仅存不可变声明。新fresh240秒/0 field初始化成功后，再接完整50 reference和新来源25/50比较。E199支线收束；无新GPU/model/数组/更新，质量NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整0/2和训练NO_GO保持。见[分项、边界及下一项](records/2026-10-11-material-guard-cpu-cost.md)。

## 2026-10-11 D-154：接受阶段日志定位，先解决完整材料核验开销
E201把当轮目录去重和有界阶段观察接入新冻结执行器，6新控制一次PASS加20保存有效覆盖，原失败套件不重跑且FAIL保持。唯一parent/worker仍在原240秒期限FAIL，父端240.033秒、外层241.325秒；11条原QPC事件显示材料捕获115.415秒、初始化前复核115.513秒，合计230.928秒。framework_enable只记录搜索路径回调返回；bank含前置原文件核验的阶段入口有记录/无AFTER，解码是否进入、GPU/model/实际forward和QUERY finally未知。两Job/Popen原关闭通过，104源/6,833历史及正文保持。接受初始化前总体瓶颈定位，尚不能唯一归因读取、SHA、身份或native资源查询；下一项先CPU分解原guard开销，再实现保持原16材料SHA/inode、原出生/Job/STOP/时钟和预算的优化。新方案验证、复核、冻结后才取得fresh 240秒/0 forward初始化正例，再接完整50 reference和科学issuer。当前每块/前后检查不删、无跨轮缓存、无TTL续期或预算扩展；E199停止支线保持收束。质量NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整0/2、训练NO_GO保持。见[阶段、边界及下一项](records/2026-10-11-native-model-init-progress.md)。

## 2026-10-11 D-153：保留首次模型初始化期限FAIL，先优化元数据检查并补阶段观察
E200实际接通原生窄初始化入口，但唯一parent/worker在原240秒期限失败，外层240.401683秒；原两Job/Popen checked关闭通过，worker_done缺失，GPU查询、E9/encoder加载、bank解码、实际forward计数及QUERY finally均UNOBSERVED。原20项19PASS/1AST FAIL保留，新namespace以原19保存PASS及唯一新eval检查组成20个不同有效覆盖，不重跑原19；93源/6,792历史及正文保持。失败后只追加一次CPU文件身份检查去重准备，新1项PASS；同一93+8文件单轮lstat从635降到223，减少412次，文件202次及原身份字段保持，目录缓存限当轮。原文件身份字段和预算不减；尚未接入冻结native，也不能唯一归因现场停滞。接受失败保全及执行准备，不接受模型初始化成功或科学结果。下一项新版本接当轮去重及有界阶段观察，仍240秒/0 forward取得现场正例，再接完整50 reference、科学Journal/coordinator和独立issuer；本轮不重试GPU、不续TTL。质量NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整0/2、训练NO_GO保持。见[实际及下一项](records/2026-10-11-native-model-init.md)。

## 2026-10-11 D-152：接受一次实际强制停止，收束停止支线并转向真实模型初始化
E199以10新CPU控制和唯一原生6.531秒任务验证不响应原STOP的worker：原5秒期限不续期，STOP发布前起5.028秒观察超时、5.035秒checked TerminateJobObject返回、5.039秒观察原worker退出码2。原OwnedStopTimeout首因保留，一次强制调用、备用kill0，原Popen物理关闭与两个Job清空及checked关闭通过；worker finally、QUERY CloseHandle与blocking入口未观察。首份离线审查因Windows CRLF日志正则误判而FAIL，原件保持；新审查仅复核同一保存日志并绑定原FAIL，不重复控制或现场。36源/6,740历史及正文保持，原失败/900秒/10000 calls/内存及存储预算不放宽。只接受单案例CPU停止可信性，不外推最坏时延、GPU停止或CUDA释放。停止支线到此收束；下一项以fresh实际证明、原材料和原生所属入口接真实E9模型初始化/关闭，先0 forward验证，再接完整50 reference、科学Journal/coordinator和独立issuer。不得用CPU夹具发实际权限或续E184 TTL。质量NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整0/2、训练NO_GO保持。见[实际事实、边界和下一项](records/2026-10-11-native-forced-stop.md)。

## 2026-10-11 D-151：接受所属STOP协作退出诊断，科学与GPU准入保持独立
E198以10新控制和唯一原生17.629秒任务核验原owner STOP、原子ACK/request/ready/STOP公开及原文件身份关联；STOP发布前起52.634毫秒观察、119.854毫秒确认退出，原5秒子限额覆盖出版与退出且不续期。原ResourceStop/OWNED_STOP保留，停止后动作callback0，原QUERY/Popen/两个Job空与checked关闭通过。31源/6,705历史及正文保持，旧失败不重试，原900/60/90秒和存储预算不放宽。接受该CPU案例的停止可信性，不推断最坏响应或活进程强制终止能力；guard尾64/IO摘要/native文件fd关闭观察与目录fsync边界明确。fresh GPU proof/model权限、模型Monitor/科学Journal、coordinator和完整50 reference issuer仍待连接；质量NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整0/2、训练NO_GO保持。见[实际事实及边界](records/2026-10-11-native-owned-stop.md)。

## 2026-10-11 D-150：接受实际原生资源监测与元数据落盘，模型权限继续独立准入
E197原v1 18控17PASS/1AST ERROR整体FAIL及0native、v2 20控PASS但唯一native8.861秒因Journal超128KiB整体FAIL均保留；新v3以21控PASS、唯一原生15.509秒/48.184MiB和2,327B独占fsync及原QUERY/Popen/Job清理接通resource-only链。23源/6,672历史及正文保持，原900/诊断60/外层90与128KiB/2MiB/32MiB上限不放宽。成功IO仅摘要、guard事件仅尾64、文件fd close没有单独native观察，不扩写证据。接受资源执行可信性，不授予GPU/model/reference；fresh proof、材料、受限模型Monitor/科学Journal、coordinator及50 reference issuer待连接。默认链、质量NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整0/2、训练NO_GO保持。见[实际结果与边界](records/2026-10-11-actual-native-resource-monitor.md)。

## 2026-10-11 D-149：接受逐文件推理源码加载，实际GPU权限继续独立准入
E196以26项新CPU控制一次PASS及9份原文件92,193字节捕获，接受6叶原字节compile、3空路径包壳、sticky拒绝和新冷后端/full v3接线。28份源、6,607历史及正文保持；未导入真实项目模块/框架或执行GPU，不宣称完整框架/DLL/ABI闭包。actual issuer与原源码inode快照关联、Monitor/Journal、coordinator及独立完整50 reference仍待连接；旧证据不升级权限，默认推理/旧VJP FAIL/完整0/2/质量NOT_EVALUATED/训练NO_GO保持。见[事实与剩余项](records/2026-10-11-exact-inference-source-loader.md)。

## 2026-10-11 D-148：接受原生CPU完整reference接线，真实模型权限仍待现场准入
E195新目录只修一项夹具错误并验证namespace等价，原69整体FAIL/68PASS/原生0保留；新2控形成70不同有效控。唯一原生CPU完整6600/33/2、原owner QPC和独立Job RSS、窗口自身历史及原Popen/QUERY/Job物理关闭通过独审。接受CPU执行可靠性，不授予GPU或真实reference权限。原上限900/10000/2GiB/8GiB/32MiB保持，诊断120秒/512MiB；没有父deadlock外层watchdog或worker独立GrantedAccess检查，不宣称OS强制wall/完整ABI闭包/实际CUDA回收。默认推理、旧VJP FAIL/完整0/2、质量NOT_EVALUATED与训练NO_GO保持。见[事实与剩余接线](records/2026-10-11-native-cpu-full-reference.md)。
## 2026-10-11 D-147：接受已知引用清理诊断，显存与真实入口另行核验
E194以原52有效PASS加唯一补测1项形成53不同有效控，原53整体FAIL/0案例保留且不复跑52；4CPU生命周期案例各一次符合预期。接受分段解绑、条件容器清空、原pair一次清理与首错/secondary事实；外部别名和hook失败存活如实保留。弱引用收集与模拟allocator不证明物理CUDA回收；默认scheduler/coordinator未切换，fresh六proof/finalseal、native具体capability/actual Monitor与真实50 reference issuer待接通。质量NOT_EVALUATED、旧VJP FAIL/完整0/2、训练NO_GO不变。见[事实与范围](records/2026-10-11-owned-backend-cleanup.md)。

> 记录会影响训练、推理、统计或论文表述的选择。候选结论不能伪装成已冻结决策。

## 2026-10-11 D-146：接受完整CPU调度与清理诊断，真实GPU准入继续单列
E193整体PASS_COMPLETE_CPU_DISPATCH_DIAGNOSTICS；54项CPU控制、3项完整正例及5项预期拒绝各一次通过独审。接受参考6600/33/2、两timing各8500/51/3、独立body/hook join、own-history位级关联与原hook一次合法清理；首发异常及close secondary保留，失败窗口不补完成。CPU合成输出非数值RK4或DiffSHEG模型，两STOP使用合成读数，journal负控仅为进入构造前的注入边界。原driver_v1预检0控0job失败、19source/111observed runtime及5890历史保持。真实GPU四门、fresh六proof/finalseal、原生capability与真实50 reference issuer待接通；不改变科学质量/加速/梯度、旧FAIL/完整0/2或训练NO_GO。见[实际事实与论文关系](records/2026-10-11-full-cpu-dispatch-lifecycle.md)。
## 2026-10-11 D-145：归档真实CPU资源STOP，完整GPU准入仍待接通
E192 v3整体PASS_CPU_RESOURCE_STOP_DIAGNOSTICS；旧v1/v2执行前源码审核均FAIL、各0控制/0native及全部原文件保留；本轮44项CPU控制、源码及独立现场审计通过，wall/RSS各一次原始终态归档。关闭只按原句柄证据记载，被终止worker duplicate QUERY仅OS回收，child无该duplicate，helper临时CloseHandle未逐项核实。四个完整GPU入口阻断继续单列；CPU合成调用不签发GPU/模型/reference权限或科学结论。E190 FAIL/E191正常及v2两ERROR保持，无GPU/模型/更新，质量NOT_EVALUATED/训练NO_GO。见[事实与剩余项](records/2026-10-11-live-monitor-resource-stop.md)。

## 2026-10-11 D-144：新CPU退出链结果归档，研究权利保持关闭

E191整体PASS_CPU_NATIVE_ENTRY_HANDOVER；5组196控通过，其中37为冻结close检查复用。已取得完整原Popen八阶段关闭及原身份关联证明，原E190FAIL不补写。无新GPU/模型/质量/梯度/更新；下一项actual Monitor/backend与fresh GPU/真实reference准入。见[事实与局限](records/2026-10-11-native-close-integration.md)。

## 2026-10-11 D-143：保留原生总体FAIL，接受已核实CPU交接局部事实

E190唯一native尝试已父/子双消费、worker0/query close/原Job close与Job0；最终Popen检查误用_closed而当前CPython3.9为closed，原成功close receipt缺失，整体FAIL保持。137原CPU控PASS，新standalone关闭组件37控PASS但未接producer/未native。独审接受证据一致性，不补原关闭PASS或重试。下一项先在独立fresh producer补逐阶段关闭证明，再接actual Monitor/backend、fresh六proof/finalseal及real50 reference issuer。无GPU/model/数组解码/更新，旧TTL不续、失败不改，质量NOT_EVALUATED/训练NO-GO、VJP FAIL/完整梯度0/2保持。见[现场与论文关系](records/2026-10-11-native-entry-capability.md)。

## 2026-10-11 D-142：接受真实bank输入接入，具体GPU issuing继续单列

E189以102项新CPU控制、guarded16材料两次原inode/SHA和真实4×16窗条件bank完整物理audit/card关联，通过本地输入接入复核。checkpoint输入独立2GiB，entry小件与新输出各32MiB；single-use CPU入口与callback无GPU authority。质量NOT_EVALUATED/训练NO-GO，旧原生失败不改、不续E184 TTL。下一项为具体parent/worker Job/QPC capability、新actual Monitor/backend、fresh六proof/finalseal和独立real reference issuer。见[证据及论文关系](records/2026-10-11-full-job-entry-material.md)。

## 2026-10-11 D-141：接受真实材料原字节与私有参考文件接线，保留具体actual issuing缺口

E188两组74项CPU控制PASS，80冻结源/5267历史路径及独审通过；固定16件材料含1.878GB checkpoint两次流式SHA/原inode核验，未反序列化checkpoint、加载encoder或核验physicalbank/device/eval/no-grad。私有synthetic reference6600/33/2独占NPZ独立重载/32窗2链自身前缀关联，timing8500/51/3，bad replay3400calls后拒绝、25调用0。见[真实边界与论文关系](records/2026-10-11-full-material-reference-files.md)。

raw输入checkpoint2GiB+非checkpoint32MiB单pass上限与原32MiB新导出预算分开，含256KiBseal与900s/10000calls/2GiBallocated/8GiB观测停止均不变；300s freshness/900s owner不renew。旧job v1仍被实际backend/support调用，v2声明材料32MiB限制及actualfactory恒拒绝未修改。下一项fresh concrete realcap/materialadapter/nativeproducer/finalseal/真实referenceissuer；不重试E187，不自动GPU或训练。真实完整reference/timing/GPU/model0，仅privatearraysdecode，未增科学结论；quality NOT_EVALUATED/formal NOT_SET/旧VJP FAIL/完整0/2/训练NO-GO保持。

## 2026-10-11 D-140：接受原CPU STOP及离线复核，保留包装器序列化失败

E187新增112项CPU控制PASS，67源/8运行时原文件与5206保护历史不变。唯一原生演练直接以基础解释器`-I -S -B`/DETACHED启动精确worker-child两角色，无console host；预定STOP 2.0305381秒、清理0.0284771秒、Job0/原Job CloseHandle成功及两原birth不活跃经独审核实。原driver在内存tuple与持久JSON list对象相等断言失败；保留AssertionError原件，不补成功native_result、不重试，单独离线关联只复核已存文件。见[原失败、STOP现场及论文关系](records/2026-10-11-direct-runtime-cpu-stop.md)。

8份文件是磁盘运行时绑定，不宣称完整stdlib/OS DLL或loaded-image custody；8GiB仅RSS轮询观察停止条件。新wrapper v2已补JSON等价与另5纯CPU控PASS，未实际原生运行；下一项fresh具体realcap/source/proof/material/finalseal和独立真实50 reference权威；300秒freshness与900秒owner分离、不续E184 TTL、不扩预算或自动原生/GPU重试。本轮为纯模型后续质量/成本对照的执行可信性基础，GPU/模型/更新/数组解码0；actual factory继续拒绝，质量NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整0/2、训练NO-GO保持。

## 2026-10-11 D-139：接受full native的CPU准备与拒绝归档，保留consolehost现场缺口

E186新增72项CPU控制一次PASS，51来源/5176历史保护及独审通过。唯一原生CPU演练在启动0.2244850秒拒绝conhost所属可执行身份；原worker握手未完成，后续outcome缺worker拒绝是同一负终态的结果。原primary监督错误保留、secondary为空；清理0.0358656秒、Job0/原handle15与原birth不活跃已独审，未自动重试。预期2秒STOP/完整角色和资源握手未核实，不能以CPU控PASS或清理成功补为实际native通过。见[原始证据与边界](records/2026-10-11-full-native-supervisor-cpu-rehearsal.md)。

下一项仅CPU审阅Windows consolehost明确所属策略与原launcher/worker/child全身份、拒绝清理，补空日志/非空source与window绑定上下文正负控；之后仍需fresh具体realcap、source/proof/material复验、finalseal issuing及独立真实完整50 reference权威。原300秒freshness与新原900秒owner分离，固定10000calls/2GiB allocated/8GiB树RSS/32MiB含256KiB seal，不续TTL、不扩预算或自动原生/GPU重试；8GiB仅观测停止条件。GPU/模型/数组解码与更新0、真实full native未接通、无质量图；质量NOT_EVALUATED、formal NOT_SET、旧VJP FAIL/完整0/2、训练NO-GO与默认/sealed保护保持。

## 2026-10-11 D-138：接受完整采样接口的CPU准备，下一项接通新原生父Job与reference文件权威

E185当前4组108项有效CPU控制通过，其中55项保持原通过回执、53项新admission v2一次通过；保留两driver导入失败/各0case及v3 1/100 FAIL。删除source custody漏拒绝已在fresh v2明确来源文件集及原QPC floor；单作业后端接口、原Monitor与独占Journal兼容冻结runtime，33/51窗合成durable/逐文件绑定验证通过。独审及43源码/5130历史保护通过。

本轮真实GPU/原生/模型0、0更新，source/fixture准备不等实际ready。factory恒拒绝且没有具体capability issuing路径；300秒freshness只用于未来入口，不续旧E184证据，完整job需新的原900秒owner且STOP/I/O/cleanup不得续deadline。原caps900s/10000calls/2GiB allocated/8GiB树RSS/32MiB导出含256KiB父seal保留，worker遥测不充OS硬RSS。下一项独立full10000原生父Job/原STOP和清理、fresh完整source/proof/material/finalseal及真实完整reference文件authority；完成CPU负控/独立入口审阅后再准备新鲜一次性有界reference。无新质量图，quality NOT_EVALUATED、旧VJP FAIL/完整0/2、formal NOT_SET、训练NO-GO及默认/sealed保护保持。见[实际CPU覆盖与下一项](records/2026-10-11-full-sampling-executor-preparation.md)。

## 2026-10-11 D-137：接受一次真实cold200成本，下一项接通完整对照执行器

E184在E183冻结29生产源保持不变的前提下，以新一次性请求/TTL运行六实际生产复核阶段及三原生metadata区间，全PASS且内外Job成员0、原handle退出0、独审通过。四开发来源batch4、RK4/50实际200calls，同步采样14.6189703秒、CUDA allocated643.642MiB；完整state_dict前后相同、eval/no_grad/0更新。5038历史路径与正式正文不变，旧失败保留。本轮不重跑349CPU控制，不把无梯度误写为训练梯度复核。

完整证据门通过同时execution_ready=false，executor/material recheck仍待接通。6600参考/8500单计时的482.426/621.306秒只是单冷首窗采样线性规划；不证明总任务900秒可行，也不能套用已消费cold链300秒TTL。下一项先完成新完整执行器、材料复验、证据准入与执行期限语义、逐窗持久化和CPU负控/独立入口审阅，再准备新鲜受限参考。无完整reference/timing或质量结果，formal margin NOT_SET、旧VJP FAIL/梯度完整0/2、训练NO-GO及默认/sealed保护保持。见[原始结果、预算和下一项](records/2026-10-11-development-sampling-cold200-actual-cost.md)。

## 2026-10-11 D-136：最终外层监督结果成为文件准入的必要证据

E183完成外层最终结果与原暂停子进程身份、退出码、原始发布inode及完整29源码集群的关联。消费者在首次请求/证明读取前验证，返回或发布前复核；残留PASS、缺失/失败seal、外来同字节替换、出生身份或原deadline不符都拒绝。349项新CPU检查8组一次全通过，44来源前后不变，4830历史路径保护，独立审阅通过；仅CPU控制逻辑验证。

实际原生/GPU/模型调用0，没有新成本、质量或梯度等价证据，训练NO-GO与formal margin NOT_SET保持。下一项现场新鲜target/生产停止与独立前门，成功后按原900秒/200calls预算安排一次cold200。旧失败不重试或续期，不改变默认推理，不读取封存输出。见[详细结果及实际前置条件](records/2026-10-11-final-outcome-admission-joins.md)。

## 2026-10-11 D-135：完成生产时钟的CPU接入，实际链仍须关联最终监督结果

E182以新消费者v6和行政执行器v2接入原始QPC descriptor/sample、原deadline、直接所属STOP、固定清理、成员exe/ppid/birth和关键原生API事实。当前9组有效CPU覆盖321项：新消费者274项，未变组件47项未重跑；最终控制前后55份来源一致，独立复核通过。原v1/v2/v3整体FAIL与各自raw保留，真实target撤销错误遮蔽原中断的缺口及同类reviewer缺口已在新版本修复。

本轮没有真实原生/GPU/模型执行，没有新成本或质量结果。E180的wall2.015秒拒绝与E181仅组件CPU实测的边界保持。原900秒/200calls、资源caps、2.000–2.010秒整数门、固定2秒清理和UTC300秒TTL不变。

下一项在新版本中关联权威外层最终seal、原出生身份/退出结果、完整冻结集群与canonical绑定，并补残留PASS/外来替换/撤销失败负控；完成后才准备新namespace实际生产停止和受限cold200。canonical残留不等于准入，旧链不重试或续期。训练NO-GO、formal margin NOT_SET、旧VJP FAIL/完整0/2、默认与sealed保护保持。见[当前版本、原始失败与范围](records/2026-10-11-production-qpc-clock-integration.md)。

## 2026-10-11 D-134：验证原生QPC停止机制，随后同步迁移生产时钟契约

E181完成私有原生QPC组件、严格整数域/出生身份与原deadline/STOP、固定2秒清理和独立UTC TTL。当前55+40+18=113项CPU检查一次通过，16份源码独审及封存通过；fixture/outer原32+9项虽然通过，独审发现未成功挂入Job的暂停进程可能残留，原FAIL与历史41项保留。新v2以精确出生身份和创建时原Windows handle清理，包括时钟异常组合。

唯一CPU原生夹具在2.0035759秒停止、0.0264771秒清理、Job空，两组跨进程握手精确通过；原2.000–2.010秒门未改。额外Job内出生身份已计入资源及退出检查，但未记录exe/ppid，不虚构其类型。该CPU结果不改变E180原2.015秒拒绝，不构成生产接入、新GPU采样成本或质量结果。

下一项按10消费者差异，在新生产源码及闭集raw-tick schema/env同步接入与CPU复核，之后准备新namespace的完整准入与受限cold200；旧链不重试/续期，不改原900秒/200calls和资源预算。训练NO-GO、模型与优化器0、formal margin NOT_SET、旧VJP FAIL/完整0/2、默认与sealed保护保持。见[本轮原始证据与迁移范围](records/2026-10-11-owned-qpc-clock-and-cpu-stop.md)。

## 2026-10-11 D-133：保留停止计时拒绝，先验证共同高精度时钟

E180已将共享读取/首次发布/同I/O有界重试/保守扫描接入core4/shared5；fresh283项生产CPU通过，19行政guard由严格关键函数等价复核转移。初次CPU279中277通过2ERROR及审查脚本v2误报均保留，生产版本只在新文件修复，无已消费源码或证据改写。

唯一新实际链只进入metadata、target和wall；target成功，wall因execution2.015秒超原2.010秒门拒绝，cleanup0.031秒/Job空；RSS/preprobe/cold/complete未启动，模型0/无新成本。当前wall FAIL保持，不放宽容差、重试target或续期。原始回执与完整所属身份由独立终态审查核验。

本地Py3.9 monotonic的15.625ms分辨率大于10ms轮询容差，支持计时量化风险，不能唯一归因调度。下一项仅按已保存CPU协议实现/验证原生QPC跨进程共同epoch、boot身份、原deadline/STOP与异常事实；不假设Py3.9 perf_counter共用起点。CPU独审后才准备未来新目录重新准入。原900秒/200calls及全部资源caps保持；完整50参考仍待成本，formal margin NOT_SET、训练NO-GO/优化器0/默认与sealed保护及旧VJP FAIL/完整0/2保持。见[本轮证据与协议](records/2026-10-11-development-sampling-metadata-integration-and-wall-timing.md)。

## 2026-10-11 D-132：保留真实前门通过及成本负终态，只在CPU补共享读取

E179在新固定目录完成target/生产wall/RSS/独立preprobe与limited200许可；唯一cost worker输入验证时WinError5，实际模型调用0/未加载权重或解码数组。239生产准备控制通过，所属退出已独立复核；CPU修复v1 24项中23成功1ERROR、v2 37/37控制PASS但clock中断证据覆盖独审FAIL，两版真实夹具未执行；v3夹具在short3次替换成功后严格拒绝launcher/writer身份混同，原负终态保留；模块v3修复39项CPU控制及新夹具v4独立通过；当前通过控制合计278。旧生产v2源码、source_freeze和实际证明不改。最终CPU模块v3先保留I/O事实，同I/O最多5尝试/75ms请求wait沿用原deadline/STOP，无递归telemetry；夹具v4用底层解释器且strict出生身份保持；CPU修复未接生产，不倒补成本、不模型重试、续期或扩预算。

下一项在新生产版本接入已通过的CPU读取/替换/扫描协议，冻结新协议与新目录并重新取得独立准入，再安排同一预算的一次cold200；取得成本后才准备双完整50参考，当前无新质量/采样耗时。正式margin NOT_SET、训练NO-GO、旧VJP科学FAIL/完整0/2与sealed保护保持。见[真实终态与CPU协议](records/2026-10-11-development-sampling-preprobe-and-shared-metadata.md)。

## 2026-10-11 D-131：完成现场producer，保留启动身份拒绝并只在CPU修复

E178完成target/stop/source-cost producer、独立loader与非循环cold200前门，当前166CPU控制；两次实际CPU停止各一次通过。唯一GPU设备查询完成，随后production stop在worker启动前因Windows boot标识不一致拒绝，模型调用0、未读权重/解码数组；本链终止，不自动重试。4新进程×5读取复现psutil启动小数漂移，原生整数BootTime修复后8新进程×8严格一致；旧目标与源码/失败记录保留并明确失效，不能改标或复用已消费目录。下一项新版本证据目录及当前target/stop/冷200成本，之后再独立封存双完整50参考。formal margin NOT_SET、训练NO-GO、旧VJP完整0/2及默认关闭保持。见[实际证据与D-131](records/2026-10-11-development-sampling-producers-and-boot-identity.md)。

## 2026-10-11 D-130：完成证据校验逻辑，现场producer与模型执行继续单列

E177独立stdlib验证当前设备、所属停止和新来源200-call冷首窗成本的绑定与范围；52CPU控制、实际只读拒绝与独立审阅通过。合成正控不能给真实许可，未来证据符合也保持execution_ready=false：当前模型材料重验、现场producer和入口连接尚未完成；200调用不推定6600/8500完整作业。E176判据/调度冻结、formal margin NOT_SET、无新质量/加速或训练，下一项先CPU准备producer与入口。见[实现、实际拒绝与边界](records/2026-10-11-development-sampling-admission-verifier.md)。

## 2026-10-11 D-129：预声明有限来源工程护栏，GPU准入实现继续单列

E176固定四train来源的多指标、显式strict0工程检查与参考/计时调度；80项CPU控制及独立源审阅通过，实际输入加载0.953秒/69.0MiB/所属退出。raw jerk没有单独好方向，0容许退化不等于感知或统计非劣界限，formal margin保持NOT_SET。v6不可执行；当前目标/来源成本verifier尚未实现，完整双50参考/现场GPU停止与成本未产生。下一项先实现准入verifier并做CPU负控，不自动派发74600调用或训练。见[判据、入口与范围](records/2026-10-11-development-sampling-criteria-and-cpu-adapter.md)。

## 2026-10-11 D-128：完成输入内容核验，新的质量与GPU执行门继续单列

E175沿用Wayne114/Scott104/Solomon81/Lawrence87四train来源，唯一CPU提取64缓存与64已有HuBERT窗，原BVH/JSON/波形物理对齐、73先行控制及独立逐字段复读通过；7.828秒、峰值647.5MiB、NPZ16.43MB，所属4PID退出/Job空，GPU与更新0。CPU输入就绪不恢复未检查/未训练/盲验证资格；旧facial保存时身份缺失及全9.77GB MDB未hash保留，数据对齐容差不充当质量非劣门。

下一项只在CPU准备有依据的预先质量判据和绑定新包的参考/对照执行入口。v4接入CPU证据但GPUexecution_ready=false；当前设备/所属停止与来源实测成本、两种子完整50步参考仍待完成，74600次/9未来任务不派发。25候选、VJP科学FAIL/0/2与训练NO-GO保持。见[实际输入准备与下一项](records/2026-10-11-four-source-condition-bank-and-gt-alignment.md)。

## 2026-10-11 D-127：登记重复使用历史，追加开发覆盖提名不恢复盲验证资格

E174在本地CPU登记416train/38468缓存窗及118条有规范化实际证据的事件，保留全历史未知。全量GT几何审计416/416、396330帧使D-126前瞻v2排除任何开发消费的strict候选为0；这一结果不回写成未消费。128旧protocol/selection提及142片，local bundle数字索引补Lawrence118后143保守排除，修订后的连续生成开发覆盖元数据资格273（69/68/68/68）。哈希E174|clip每speaker提名Wayne114、Scott104、Solomon81、Lawrence87，全部train/GT已用，仅提名未备条件包、不执行；不宣称全历史完整、盲验证、未训练或独立录制会话。

唯一CPU构建3.125秒、184输入，18+20检查、190绑定独立复算及195绑定范围审阅通过，本轮GPU/更新0。E127八check原模型闭环已实际消费；E132四check与E144四reserved仍保护。下一项仅CPU实现四提名64条目条件提取与物理GT对齐/内容身份门；v3已明确改研究范围，quality margin/新wall与停止证明未就绪，74600调用/9未来作业不自动派发。25仍效率候选、VJP科学FAIL/完整0/2及训练NO-GO保持。见[实际登记和下一项](records/2026-10-11-development-source-registry-and-nominations.md)。

## 2026-10-11 D-126：保留25步效率候选及手指护栏，CPU登记后续来源

E173仅CPU合并E169原两片与E172原四片的已审核JSON，6train片/4speaker/2嵌套种子，RMS/PCK/GT ratio按真实支持重建，保留全部源/阶段/左右手指/双种子例外。合并手臂姿态+0.1086%、手指−0.1640%、嘴颌+0.0153%，手指jerk+1.2127%，完整逐源6/6增加；原batch2/4分别节省51.1761%/49.6288%采样，单次有序观测不跨批宽合并。25+25+20检查及102168独立数值通过，PNG实际已查看；本轮新模型/GPU0。

25继续是效率开发候选，不能据平均姿态变化晋升默认或宣称非劣/自然度/泛化。下一项仅CPU汇总全部已消费开发source及物理支持metadata registry，覆盖未知不称样本全新；按固定metadata规则预选额外开放train片并冻结准备。前瞻v2的4次/seed ABBA/BAAB只平衡测量顺序，untimed50门仍先行；重复间交错seed并全留时序。6600参考+8×8500=74600调用只是未执行算术规划，source/margin/wall均未就绪，不自动派发9作业；原cap和VJP FAIL/完整0/2、训练NO-GO、sealed/reserved保护保持，正文未改。见[实际汇总及设计](records/2026-10-11-e9-six-source-cpu-quality-summary.md)。

## 2026-10-11 D-125：保留25步效率候选，先CPU统一六来源口径

E172原四片两种子完整闭环的唯一9900NFE作业通过6600调用处完整50位级门，父359.906秒及零更新/清理；正式同步采样216.612→109.110秒节省49.6288%，合并手臂/手指姿态+0.0358%/−0.0665%、嘴颌+0.0038%，手指jerk+1.1718%。全部来源和首30/后150/整体保留；接缝和段内过强未解决。47+65+32生产检查、377实际绑定及288893独立标量通过，原门未放宽。

25保留效率开发候选，不改默认或宣称正式非劣/自然度/泛化。下一项仅CPU核对E169已有原batch2两片与E172新原batch4四片的共同统计口径，保留批宽/计时分层后汇总六开放来源，并提出新来源/重复计时/顺序控制的前瞻方案；不把旧两片加新四片称为本轮六片新GPU执行，不自动再开第二模型作业。原VJP科学FAIL/完整0/2及训练NO-GO、sealed/reserved保护保持，正式正文未改。见[完整结果、例外与下一项](records/2026-10-11-e9-batch4-closed-loop-quality-comparison.md)。

## 2026-10-11 D-124：按原batch4实测成本准备完整质量对照

E171唯一四片冷首窗200次实际批量调用、7.891秒同步采样、父29.781秒，26112坐标bitwise、模型不变/无梯度/零更新及所属PID退出通过；32+91生产CPU检查、独立67输入/88源与实际复核完成。9900调用线性估算412.4945秒，加20%敏感性494.9934秒仅算术规划，不保证900秒或代表稳定/端到端效率。下一项另做原batch4完整自身历史两种子/16窗25/50执行与联合评分版本，原900秒/10000调用/内存/导出门保持，全部完整50新归档门先于任何25；六片仍原4+2布局，未来两作业各9900/总19800，不复用冷窗入口扩大预算。新完整50/六片25质量未执行，25仅开发候选；接缝与段内联合复核、原失败/容差与正式正文保持，不长训、读sealed或改默认，VJP FAIL/0/2及训练NO-GO不变。见[实际成本与边界](records/2026-10-11-e9-batch4-cold-window-cost.md)。

## 2026-10-11 D-123：保留接缝与段内联合证据，按原批宽扩大开发覆盖

E170实际CPU复核120边界/8链，62924独立数值通过；接缝45/177=25.424%位置承载生成手臂约40.7%jerk能量，GT16.603%，段内仍约2.06倍GT。50/25均有此现象，不把描述定位升级为机制或自然度结论。六片/四speaker完整输入和E9旧归档26.84MB已组包，9546528元素bitwise核对；E148缺历史completion事实保留，旧seed来源另核验。保持原batch4+2布局，先实现并CPU验证batch4冷首窗200NFE成本入口/现场身份及停止门，再以实际成本决定原900秒/10000调用预算内分组对照，全部50新重放必须先于任何25。batch2三重复单进程估算1124秒越界，不恢复旧29100计划或扩预算；计时稳定性/顺序效应尚未实测。25仍开发候选，六片新质量未评估；不选训练lambda、不读sealed或改默认，VJP FAIL/0/2、训练NO-GO保持。见[实际统计、图与下一项](records/2026-10-11-e9-seam-localization-and-open-source-expansion.md)。

## 2026-10-11 D-122：用完整闭环实测支持25步候选，先扩大开发证据

E169实际完成9900NFE/66窗/4链、全50归档bitwise门、零更新及清理，父394.906秒；50→25同步采样245.042→119.639秒，约节省51.176%。平均姿态/表情变化小，但手指jerk+1.2856%且逐片后段有+2.6539%例外，两种步数的接缝jerk仍约3.84倍GT。40+30+18CPU检查及73470质量/231计时数值独立复算差0。25只作为低成本开发候选，不改默认、不宣称正式非劣/自然度/泛化；下一项先CPU冻结扩大已开放源片、计时重复和接缝/尾部协议，另scope/暖场和累计预算如实计算。训练NO-GO、sealed holdout和旧VJP科学FAIL/0/2保持。见[完整实测与图](records/2026-10-11-e9-quality-first-closed-loop-comparison.md)。

## 2026-10-11 D-121：首窗真实成本取得后，另建完整质量优先对照

E168 v2一次冷首窗200实际NFE/7.391秒，全坐标bitwise重放，父23.891秒及清理通过；独立审计/558旧路径保持。成本规划支持原900秒内一次9900NFE完整质量优先尝试：保留两片/两种子/全部窗口，50先全归档门后25，两个暖场单列；旧三重复29100方案和失败证据不改，不把规划当实际完成。见[本决策时的首窗事实](records/2026-10-11-e9-single-window-cost-probe-result.md)，后续真实执行另见E169。

## 2026-10-11 D-120：修复Windows心跳后，先重放成本再回到论文质量主线

E168 v1在模型构造前因心跳替换WinError5停止，真实前向0；保留负终态与独立清理。独立v2 CPU修复47回归、真实共享冲突221更新及独立6项控制通过，保留原deadline/stop及持久错误拒绝。后续新目标前门/新就绪协议后做同一200NFE/120秒探针，再直接推进完整25/50自身历史质量和耗时；不借修复重写旧证据或自动扩预算。见[当轮失败、修复与范围](records/2026-10-11-e9-single-window-cost-probe.md)。

## 2026-10-11 D-119：保留真实墙钟负终态，先补阶段保存再测首窗成本

E167在本地RTX4070 SUPER完成现场身份、实际owned墙钟/RSS停止证明与独立执行协议冻结后，一次推理触发900秒父墙钟。900.079秒含清理、0更新、所属PID退出，12输入/80源/207旧证据保持。没有阶段输出或计时封存，不能确认50重放通过、25开始、完成窗口或实际NFE；不把计划29100calls或心跳序号作为实际调用量，也不把发布门的通用错误解读成清理失败。本轮不GPU重试、扩预算或训练。

下一项先在CPU完成独立版本的逐窗/逐链持久化与硬停止复核，保留原采样算术、50bitwise门、三重复顺序及预算；旧冻结源和本次runtime保持。新协议与新输出目录另行准入，先冻结200NFE首窗50步成本探针，再按实际成本规划完整对照。探针只提供重放和成本，不是25/50质量或正式效率证据；论文正文及默认推理保持。见[实际终态与观察缺口](records/2026-10-11-e9-local-gpu-bounded-attempt.md)。

同轮CPU修复已完成：9/9检查，输出/调用顺序与原调度器一致；实际3秒CPU硬停后3个封印合成窗/600夹具调用保留，未封印下一窗和最终NFE未知。默认无框架/模型/输出，GPU入口拒绝；200NFE/120秒首窗设计卡仅CPU准备，执行入口、版本化协议/目录与现场门未就绪。本轮不再启动GPU，旧真实负终态不升级。

## 2026-10-11 D-118：冻结E9自身历史25/50步只读对照，真实质量与耗时仍待执行

将D-117的下一科学问题落实为E167协议、直接encoder/FM推理和联合评分器；固定两条已开放train片/两种子/180帧、各自历史、零后处理、三次同步计时交错顺序、全部指标与重复保留。50步第一重复完整链须逐字节重放E149后才开始任何25步；计划29100场调用，900秒/30000calls为拟议停止上限，非实测成本。当前12输入/80源码及E9流式SHA已冻结，E14969旧源中4处变化明确；46+28+41共115CPU检查及230400历史坐标核验通过，Windows真实所属CPU子进程停止/清理确认。两个默认入口无框架导入，未就绪推理/评分拒绝且无runtime产物；旧50双置烟测仅夹具，未生成真实25步或采样计时。根辅助核验两次错误与最终v3保留，研究源/协议未改。目标GPU环境/设备与墙钟/RSS停止证明未完成，execution_ready=false；下一项现场前门和新执行就绪协议，不自动训练、默认晋升、重试或扩预算。旧VJP FAIL/完整0/2及正式正文保持。见[实际准备、科学支持集与下一项](records/2026-10-11-e9-closed-loop-quality-efficiency-preparation.md)。

## 2026-10-11 D-117：优先取得质量与效率证据，合并反向暂列优化支线

依据用户对论文关联和工作价值的询问及继续授权，完成E165/E166已有输出的CPU联合重评分。旧E14固定历史25/50/100步的若干合并指标变化小，但存在手指速度逐片差异，解析NFE不作实测加速；E149区域表显示E9嘴/颌误差高于原版，而原版仍有160.428°相邻手臂跳变，保真与尾部风险共同保留。下一项改为固定E9的完整自身历史25/50步质量—采样耗时对照，先冻结只读推理协议；新卡仍是设计，不授权GPU、更新或默认晋升。G0/G1及合并VJP归因暂列可选优化，旧等价FAIL/完整0/2不改；不是所有科学小实验的普遍前提。若改用参照反向实现做滚动监督实验，须另核其起点、目标、状态与成本并冻结配方，不据本轮CPU统计选择lambda。46项合成检查、独立5190项复算及PNG/PDF交付；E165首启身份门拒绝留存，v2直接入口复用未改分析核心。正式主表、正文及冻结历史保持。见[新质量证据、执行边界和科学实验卡](records/2026-10-11-research-focus-and-quality-profiles.md)。

## 2026-10-11 D-116：本地隔离目标输出梯度，GPU路径对照只冻结设计

依据用户本地继续推进的要求，将E163后续CPU设计在F:\study\DiffSHEG完成。名称布局v2的共享30秒协作计时修正保留v1；CPU输出叶点10VJP/11520坐标、1.813秒/RSS509026304字节，combined重复bitwise，原序sum对combined原门0超但8876坐标非bitwise/maxabs0.0006103515625。独立核验11小map及四branch计数，17layout+10cotangent+7plan共34项分别通过，11input/7analysis source、110冻结资产+9历史身份保持；协议SHAaec25754d8c7c54bb8cdff189e6b6ba3ce4043fcbaeda7005bfe9c1ac4226609。本轮无网络/E9/旧raw参数读取、GPU/场调用/参数VJP/优化器更新，论文正文及R003/R004历史不改。Windows worker60秒/2GiB为协作限制，父75秒仅direct Popen child，不声称hard RSS/pidfd/进程树强停新证明。设计状态CPU_OBSERVED_GPU_CONTROLS_PROPOSED_NOT_EXECUTABLE，不授权G0/G1。G0拟输出10VJP/0field，G1拟完整cold RK4/50 primal800+4VJP各≤800=≤4000calls、4全map/3GiBexport/600秒；这些为未实测停止上限。原生hook和N1/N2全参数位级重复、N1/I1全参数原容差复现为归因前置门；I2的J(sum q)不能替代八参数VJP的sum(Jq)，下游superposition与唯一operator仍未知。CPU通过不修复E163科学FAIL、旧完整0/2或准入NO-GO。下一项仅本地G0默认校验执行器及负控制准备，不自动GPU/重试/延期/训练。见[实际资料、源码审计、边界与计划](records/2026-10-11-vjp-path-cpu-isolation-and-design.md)。

## 2026-10-11 D-115：闭合真实分量负结果，下一项仅设计可检验VJP路径差异

E163目标CPU192项191通过/1 Windows跳过及Linux外层10/10通过后，只执行一次cold完整RK4/50、1800秒/9600calls/0更新；真实1177.631907秒含清理，原联合数值门失败，无timeout/ResourceStop/第二错误，所属进程与GPU退出确认。12物理map含八端点各552参数；独立CPU复核92.332720秒含清理/300秒8GiB预算，完整156042224坐标身份及资料有效，但scientific/accepted=false。original超门0、weighted154961/416参数、total154469/417参数；两total派生worker摘要匹配。固定顺序split与one-round重放全部bitwise复现fresh；reverse0超门、pairwise6、float64cast3，替代算术不替代原门。certified exact仅133682783坐标，22359441未评估/oracle0；全坐标float64误差界最大2.5911954935791263e-11，combined-to-sum确定超fresh允许差154943、fresh-to-sum3、uncertain均0。这支持量化参考累加与combined/端点VJP剩余差异，不能唯一定位GPU operator。7539589120字节归档完整回收，6689成员全部大小/SHA验证；独立review与整包同SHA、manifest/摘要/外层归档证据关联匹配，110本地源码及旧历史保持。本轮负结果与资料闭环完成，下一项只做CPU/协议设计，列出VJP路径差异的可区分假设及对照资源门。保持R002/旧记录/110冻结绑定、E161/E162完整0/2、原容差/预算、质量NOT_EVALUATED及训练未授权；不自动GPU重试、换累加规则或开训。见[真实终态、完整CPU分量分析及回收核验](records/2026-10-11-component-diagnostic-target-execution.md)。

## 2026-10-11 D-114：收窄到分量观测与CPU协议准备，保持原等价门与预算

E162六map不足区分端点GPU VJP与八项参考累加，因此冻结E163新版本，借用既有reference VJP返回的只读CPU数组逐端点流式保存，不增加VJP/call。12物理map包含八端点及两路径original/weighted，省略两raw total，改由float32合成并核worker字节摘要；完整552参数/156042224坐标，含预留导出7651376384字节<原8GiB cap。新执行范围收窄到原cold一例、RK4/50、1800秒/9600calls/0更新，不自动self、重试、扩时或改tol；此处CPU准备完成，不授权GPU。统一92/92 CPU检查通过：纯数据21、契约10、runtime11（含集成1）、资料26、protocol7、runner17；测试55.422秒/父61.25秒，原97+新13+历史5身份前后保持，初始各失败版本保留。协议SHA为2b651b181f1b9988dae8a5960345e0f7f437c9452b16325de820dc00c496101c，默认VALIDATED_NOT_EXECUTED，无checkpoint反序列化/更新；后续新GPU任务另列开放，实际终态另建记录。float64不无条件称精确，完整复核关闭逐坐标整数oracle，以误差区间量化；exact比较覆盖明确，parent回调约束总deadline。262144坐标CPU成本样本0.109秒仅合成，不替代156M完整I/O或GPU成本。保持E162负终态/0/2、R001/R006/R007及D113历史、quality NOT_EVALUATED、training未授权/NO-GO。见[新协议冻结及统一CPU证据](records/2026-10-11-component-diagnostic-preparation.md)。

## 2026-10-11 D-113：执行获准零更新检查，保存真实坐标失败与完整原始资料

用户明确要求把材料传到有GPU的服务器并继续推进后，将8份开放输入/配置/原协议/统计传至westc，复用同SHA E9；目标CPU100项99通过/1 Windows跳过、外层6通过后执行E162原冻结两例范围。cold联合门失败、self未启动，完整0/2、更新0、1121.287177秒含清理，GPU与所属进程退出；97份源码/E9身份保持，无第二次GPU重试。六map独立NumPy复核为DIAGNOSTIC_EVIDENCE_VALID但observed_equivalence=FAILED：original梯度匹配，weighted416/total417参数超容差，另9分项匹配；状态/B1/实际9600calls为worker观察。首次CPU复核nofile1024拒绝留存，仅新CPU进程调至16384后复核成功，未改科学阈值。3357成员、3768504320字节原始归档完整回收、全部成员SHA匹配；小JSON核对v2 exit0/0issues，最终完整性审计仅资料PASS。六map独立CPU分析在300秒/8GiB内完成，全程68.765秒/RSS272592896字节、3312raw当前SHA核验、0新增VJP/call；original bitwise相同、两分支total与float32(original+weighted)bitwise相同，差异恒等残差0，未发现额外total合成不一致。weighted154961/total154469坐标仍超原门，最大失败差0.0031580925/0.0031585693；global maxabs0.0205078125所在坐标未超门，多数失败不在接近零参考值。缺八端点分量raw，不能唯一定位GPU VJP或八项累加贡献。工程仍TERMINAL_GPU_RUN_REJECTED、0/2，质量NOT_EVALUATED、训练NO-GO/未授权；下一项仅区分端点VJP与累加差异的版本化协议及CPU准备，不自动GPU重试、扩时/改阈值或补写旧E161根因。R006/R007与冻结资产保持，见[真实证据、CPU分析及边界](records/2026-10-11-combination-diagnostic-target-execution.md)。

## 2026-10-10 D-112：冻结失败观测新版本，仅CPU准备完成

E162完成版本化联合门分项、受预算约束的已有梯度/输出/状态导出及模型外复核，统一82/82 CPU检查通过、0跳过，全程97.743376秒；新协议SHA为`a5eeeb7766b7b7138f4579269e64dbcb1346d635fcfeeb633ecd0f5e6b3f4ce9`，绑定原86份源码及11份追加实现/测试/包标记，状态CPU_PREPARED_REAL_GPU_NOT_RUN。测试前后90项历史literal SHA均保持，旧E161真实仍0/2，原失败分项未知。完整map与部分累积/失败终点观察分开，缺失不作断连None，ResourceStop后拒绝导出；不增加VJP/call、容差或1800秒/例、3600秒deadline，失败资料有效也仍科学false。纯CPU原标量差异负控制定位成功不补写真实根因。默认CLI仅VALIDATED_NOT_EXECUTED；本轮未GPU重试、反序列化E9、更新或训练，质量NOT_EVALUATED。westb只读查到同SHA E9、开放输入/配置及5份统计，但无当前E161包；E158源码69/86，实例无GPU、0.5CPU/2GiB，LMDB38468条仅元数据。下一次GPU范围另行明确，完整GPU任务保持开放。见[新协议、实测CPU及材料边界](records/2026-10-10-combination-failure-diagnostic-preparation.md)。

## 2026-10-10 D-111：接受负终态，下一项仅准备分项可观测协议

E161在新目标CPU监督器18项17通过/1 Windows跳过、外层6项及合成runtime8项通过后进入真实GPU；cold_start联合等价门抛出异常，self未启动、完整0/2，accepted=false、0更新。外层与GPU父监督清理通过，1134.396秒含清理，GPU退出；30成员失败归档全部哈希通过，最终模型外审计7项证据检查通过且唯一RunRejected，独立终态链复核一致，正式TERMINAL_GPU_RUN_REJECTED。run无raw/report/result/review/finish，完整场调用数未达验收，不能独立坐标复核或定位梯度/None、生成/入口输出、B1、原CFM标量及八终点值中的失败项。保持冻结86源码/E9/协议、容差和质量NOT_EVALUATED，训练未授权；不GPU重试或放宽阈值。下一项仅准备保存联合门分项与可复算失败材料的新协议，完整两例工程任务仍开放。R005及operations_v1历史保持。见[实测、归档、审计边界与下一步](records/2026-10-10-gpu-combination-target-execution.md)。

## 2026-10-10 D-110：等待当前SSH入口，真实GPU未执行

E161本地WSL Linux监督器预检18项17通过/1 Windows专属跳过，19份监督回执清理通过；最终外层Linux CPU v5六项通过，bootstrap先暂停并确认pidfd/开始时间身份后才执行请求命令，初始化失败拒绝执行；v4夹具时序失败保留，非GPU重跑。历史与配置中的两SSH入口均未取得banner，未发送凭据或执行远端命令。当前WAITING_TARGET_SSH_GPU_NOT_RUN，不以WSL代替目标主机CPU准入；取得有效入口后须先完成目标事实及CPU预检，再按D109原冻结范围执行两例。86绑定源码和协议SHA保持，每例1800秒/全程3600秒无自动重试或扩时。质量NOT_EVALUATED、训练未授权；科学lambda、一步更新和pilot未放行。见[实测范围、原始证据与阻断](records/2026-10-10-gpu-combination-execution.md)。

## 2026-10-10 D-109：冻结真实GPU零更新组合检查，保持工程与科学边界

E161独立绑定现86份源码及开放输入/E9身份，不复用旧68-source运行准入。固定Scott144123 cold/self，完整RK4/50；原损失VJP消费后恢复B0，再加权rollout VJP，八项1/8仅工程系数。fresh八分量VJP逐参数参照纳入9600/10200场调用与1800秒/例、3600秒全程；GPU与独立CPU复核共用硬deadline，无案例重试、延期、裁剪或优化器更新。父监督进程树、严格心跳及清理，CUDA为allocator/遥测而非硬物理VRAM。87项CPU检查86通过/1 Linux现场跳过；执行前目标端CPU预检。当前PREPARED_NOT_RUN，数值容差不是质量门或训练lambda。见[协议及完整范围](records/2026-10-10-gpu-combination-executor-preparation.md)。

## 2026-10-10 D-108：开发证据整合正文，正式主表保持边界

将E148–151已交付的共同身份比较及负结果整合到第四章，E153–158工程诊断单列；统一摘要、贡献与第五章。正式主比较/表示消融/同条件效率空表保持；两片两种子的已训练开发比较、未匹配训练预算、零更新工程诊断不升级为泛化或质量优势。见[整合及核验](records/2026-10-10-thesis-evidence-integration.md)。

## 2026-10-10 D-107：两分支梯度组合的CPU契约，科学权重仍未选择

工程实现先消费train原损失VJP并记录B1，再恢复B0，在eval完整RK4/50图上执行一次加权终点VJP，按参数组合；零更新最后恢复B0及完整状态。固定八项1/8只验证算术和生命周期，不据E158范数选择正式lambda。19项CPU检查及cold/self完整合成图通过；初版混合精度夹具失败后仅统一合成dtype，严格阈值保持。真实GPU执行器、硬看门狗、当前源码/输入绑定、真实容差和参考梯度预算仍缺，成本草案不可执行或准入；未训练。见[E160实现、失败留档与剩余条件](records/2026-10-10-rollout-gradient-combination-preparation.md)。

## 2026-10-10 D-106：独立eval与训练分离，检查点和缓存只读

独立BEAT eval直接加载所选checkpoint，不恢复optimizer，不进入训练循环、不记录wandb、不写latest/best，不强设debug或epoch。共用原评分循环，保持prefix提交切片及指标归约；隔离RNG、BN buffers与混合模式。缺LMDB拒绝，分布式/TalkSHOW独立eval当前明确拒绝。启动时版本全仓436项及增量相关检查通过；本轮没有真实模型采样、验证集评分或权重更新。见[E159](records/2026-10-10-read-only-evaluation.md)。

## 2026-09-28 D-105：剩余五例完成，跨批次八例诊断通过；下一项只准备合并反向协议

用户授权的E158已按原预算结束：单worker串行五例、每例1800秒、聚合7200秒，逐例验核通过才继续，失败停止且不自动延期的规则保持。新增五例完成、跨批次8/8；聚合顶层2022项、新五例嵌套6912项、bridge嵌套3162项均零失败；四组同帧/入口bitwise、四组跨seed距离已保留；外层5039.46秒，0更新，本轮进程已清理。E154原三例与E158五例形成八个不同预定案例，E157仅桥接原self、不新增案例，不称单轮八例连续执行。见[完整结果与证据](records/2026-09-28-rollout-stage0-tail.md)。

保留十分量/45对关系、全部物理指标和None语义；梯度尺度/符号只作探索性描述，不从两种子相关性选择lambda，不把原始梯度cosine解释为裁剪/Adam后质量收益。十次独立VJP的诊断耗时不能直接换算一次加权backward或正式训练吞吐；质量仍NOT_EVALUATED，训练未准入。

下一最小P1仅为“单一组合的零更新反向等价/成本协议准备”：明确固定配方、逐参数合并反向核验、实际成本及停止预算。CFM train BN与rollout eval buffers的生命周期须先核验；可比较先CFM VJP、再一次加权rollout VJP、最后统一clip/Adam的两次VJP备选，不冒称一次总反向。零更新恢复B0，未来一步两臂持久post-CFM buffers须一致。当前不选择实现、不冻结或执行新GPU检查，不进行优化器更新；后续一步配对试验另立协议。既有完整50步/双历史/多指标保护边界不变。

## 2026-09-28 D-104：完整单例优化重放通过，下一项补齐五例跨批次诊断

E157保持十项梯度摘要/45关系及生成结果，3162项复核通过；评估器1174.111→1011.038秒，父进程1024.325秒，0更新。保存实际入口后补全14项独立边界复算。旧与新只有一次归档重放对照，不能当作训练吞吐或随机重复测速；旧未保存原始参数梯度，摘要一致不升级为原始向量证明。

允许以此桥接证据准备剩余五例：单worker、每例1800秒、拟聚合7200秒，失败停止，不自动延长。当前覆盖仍3/8、下一批未启动；跨批次补齐后仍须审完整梯度尺度/冲突、多种子和多指标，再冻结有界更新方案。见[结果、限制与排程提案](records/2026-09-27-rollout-stage0-fullcase-replay.md)。

## 2026-09-27 D-103：局部GPU优化通过，下一项核验完整十梯度案例成本

E156在同一真实E9完整RK4/50图上确认，实际片段两段归属检查从旧111.29秒降至约4秒，消除1200次重算，82944个原始局部梯度值独立精确通过。启动时CUDA统计初始化顺序错误在0调用处被安全拦下，修正只增加CUDA init/set_device；旧失败、源码包与新协议分别保留，修正版外层590秒，两轮累计执行192.87秒，未扩原600秒预算。模型/Adam/RNG保持，0更新。

允许将该局部优化纳入下一版完整案例评估，先在预冻结预算下对照已有self-history的十项梯度摘要、45组关系和完整指标，实测所有阶段与端到端成本，再决定剩余覆盖排程。E156不测八项参数VJP或范数缓存收益，不构成完整阶段0、训练效率或质量准入；真实覆盖仍3/8。见[实测、边界和后续](records/2026-09-27-rollout-stage0-gpu-cost-probe.md)。

## 2026-09-27 D-102：先采用等价诊断优化，再用单例实测决定完整排程

E155以新增文件保留E154原68份冻结源码，实现实际拼接图的两段归属检查、范数缓存及带身份的阶段日志/入口历史。8组合成完整RK4/50的输出、十项原始梯度、45组报告保持，42项相关测试通过；field calls减少12%只属调用计数结论。真实GPU覆盖仍为3/8，不能把CPU结果或后续微基准算作完整案例，也不由大显存直接提高聚合内存额度或启动训练。

下一项先实现独立单例600秒/2200calls成本对照包，在同一真实保留图测新旧局部探针；其不包含CFM和八项终点VJP。通过后才审一例完整新版诊断与8例总预算。暂不采用未过数值等价门槛的batched VJP；训练目标/系数/频率不变。见[实现、验证局限与具体提案](records/2026-09-27-rollout-stage0-optimization.md)。

## 2026-09-27 D-101：阶段0先逐项测真实终点梯度，不先选新训练权重

E154固定8例、完整RK4/50和真实生成历史，分别求8终点分量与原CFM/原总损失梯度；主CFM保留train前向及真实语义加权，rollout使用eval前向。原模型、buffer、Adam和随机状态保持，阶段0没有优化器步。57项相关CPU回归及协议冻结只证明准备可执行；后续服务器最多3600秒、CUDA分配32GiB，超限停止且不缩步/缩例。全部完成也只进入科学复核，不自动选择权重/辅助频率、启动一步/批量训练、晋升默认或开启封存数据。见[具体协议与证据边界](records/2026-09-27-rollout-stage0-preparation.md)。

实际执行于同日按3600秒上限停止：完成Scott三例，第四例未完整保存，Lawrence未覆盖；已保存部分2579项检查/660项数值对比0失败，整体仍为未完成。约20分钟/例主要包含八次独立终点反向，不能据此否定单次加权训练的可行性；物理高阶梯度未经尺度校准，也不能直接等权相加。后续成本改动或案例并发需另立协议，明确聚合RSS/gradient-bank/CUDA及统一deadline，不能复制进程放大旧额度；未通过等价检查的batched VJP暂不采用。见[终态、归档与后续方案](records/2026-09-27-rollout-stage0-remote.md)。

## 2026-09-27 D-100：基础契约通过不等于模型质量准入

E-153已把旧训练短窗配方共享到custom入口，并补上动作/面部统计、说话人覆盖、本地HuBERT与检查点身份；通用best只标记诊断用途，真实部署需独立的预冻结双历史多指标报告。92项相关回归通过，但旧音频cache producer与缺字段面部cache仍明确未认证；新时间戳/有限上下文协议未实现且不能喂给旧权重。下一步转入E152稀疏真实终点方案的完整50步阶段0目标/梯度/成本协议，不因工程PASS启动批量训练、换默认权重或读取封存样本。见[实现与证据](records/2026-09-27-training-foundation-contract-implementation.md)。

| ID | 日期 | 决策 | 当前状态 | 主要依据 | 重新评估条件 |
|---|---|---|---|---|---|
| D-001 | 2026-08-30 | SO(3) 释放长度暂不修改默认值 7；`blend=5` 仅作为候选 | 候选，未冻结 | [R-2026-08-30-001](records/2026-08-30-transition-blend-validation.md)：三段中 5 帧更接近 GT 动态，7 帧最稳但偏平滑 | 完成全验证集关节级统计和 `blend5/7` 去标签盲评 |
| D-002 | 2026-08-30 | `beat_FM_aa_x0_aligned_v1` 作为当前有效主实验；旧 HuBERT/动作缓存不对齐的实验只用于历史趋势 | **已废弃** | 后续跨模态复核发现 E-007 的 120 FPS 动作和 60 FPS 表情仍被按 15 FPS 索引 | 由 D-004 替代 |
| D-003 | 2026-08-30 | 最终默认值只在 `blend=5/7` 的全验证集独立顺序推理和去标签盲评后冻结 | 评估中 | [R-2026-08-30-002](records/2026-08-30-full-validation-protocol.md) | 100 窗口预检通过后执行全量；按预注册的安全、保真与动态规则选择 |
| D-004 | 2026-08-30 | 正式模型必须使用 `beat_4english_15_141_sync_v1`：动作/表情统一 15 FPS、音频 16 kHz，运动 v3 与 HuBERT v3 必须绑定时间轴 manifest/cache ID；E-007 不再是主模型 | 已冻结 | [R-2026-08-30-003](records/2026-08-30-cross-modal-temporal-alignment-repair.md) 与 E-010 的 5-epoch 全量试跑 | 用户明确确认后才能启动新的 500-epoch 正式实验；完成后再重跑同步和后处理评估 |
| D-005 | 2026-09-02 | 不冻结 blend5/7 为最终推理默认值；先验证 blend7 加局部 SO(3) 速度/抖动安全层 | 候选，未冻结 | 用户在落地修正版视频中确认两个预测均有明显抖动和小臂快速旋转；E-013 有界统计 | 用户视觉确认后跑全验证集修复前后统计；仍不得把安全层写成纯模型能力 |
| D-006 | 2026-09-02 | 最终动作连续性改用显式 24→10 前缀条件训练、条件/无前缀混合、已知帧 temporal anchor 与未来/边界/手臂 tail loss；按“缓存预检→单批次 smoke→五轮 pilot→顺序/首窗纯输出验证”放行，全部关闭 release、限速和平滑 | 已冻结为验证流程，模型结论待验证 | [R-2026-09-02-002](records/2026-09-02-root-motion-continuity-repair.md)：旧损失稀释、首窗分布外、空条件崩溃风险与模型不知道已知区；完整 release 仅为结构诊断 | canonical sync-v2、smoke 和 5-epoch 两类纯输出验证通过后，由用户明确确认是否启动 500 epochs |
| D-007 | 2026-09-12 | 因纯输出翻转高度聚集在 10 帧自由段末端，下一准入实验改为 20 已知 + 10 提交 + 4 前视；前视帧训练但不得写入长序列或下一窗口条件；保持 axis-angle 和全部后处理关闭以单独检验端点上下文 | 已冻结为有界消融，最终模型未冻结 | [R-2026-09-02-002](records/2026-09-02-root-motion-continuity-repair.md)：epoch 16/19 的 offset 9 分别占 79/159 与 67/113 个 >60°/帧事件；原论文线性 blend 只覆盖交叠入口 | 单批次 smoke、5 epochs pilot 和相同 100 窗口提交区统计通过后，才决定是否做 20 epochs；500 epochs 仍需用户明确确认 |

## 2026-09-21 D-007 准入结果

E-017 已实际完成 smoke、5 epochs 与同 100 窗口纯输出，**未通过更长训练准入**。
同预算、同物理时间范围内旋转 MSE/jerk/幅度过冲退化，最大前臂步进仍为 179.81°/帧。
表情系数误差与部分异常计数改善，不足以放行。保持 20/500 epochs 阻断与推理默认值
不变；追加 GT-prefix 对照定位分布偏移，后续任何修订仍需重新经过有界准入。
依据：[本轮证据](records/2026-09-02-root-motion-continuity-repair.md)。

## 2026-09-22 D-008：保留正确数据契约，阻断更长训练

E-018 完成新缓存、smoke、五轮试训和 100 窗口纯输出。同物理帧中极端翻转明显减少，但动作 PCK 和表情保真度退化，jerk 仍约 GT 的 3.9 倍。**保留主值轴角/已知条件/归一化与绑定等正确性修复，不回退错误缓存，也不自动扩大训练或冻结新默认值。**

下一步优先定位自身预测前缀累积与表情分支误差。GT-prefix 只作定位上界，需与自身前缀共享相同随机流；不得把该诊断误认为可部署质量。任何修订须重新通过有界准入。依据：[E-018 证据](records/2026-09-22-principal-v4-validation.md)。

## 2026-09-24 D-009：v5-A 保留候选，不以平均改善放行

E-019 完成五轮和 100 窗口纯输出，整体 jerk、前臂峰值与表情总误差改善，但仍有明显段内抖动、幅度过冲及 Solomon/嘴部退化。**不自动延长 20/500 epochs，不冻结推理默认值，不叠加后处理来宣称根治。**优先针对退化片段做固定权重的历史分模态介入，分别定位前缀误差累积与真实前缀下的段内抖动，再明确下一次单变量有界实验预算。依据：[E-019 统计和视频](records/2026-09-24-local-v5-pilot-validation.md)。

D-009 后续核验：原轨迹 70 窗精确匹配，局部 GT 手势历史介入显著降低 Solomon 原峰值，但 Wayne 仍有明显段内抖动；50→200 步几乎无改善。保持 50 步及长训练禁入，下一步仅准备训练历史来源的有界单变量对照，不混入验证样本或同时加大全部时序权重。见 [精确回放](records/2026-09-24-v5-exact-replay.md)。

## 2026-09-24 D-010：否决朴素生成历史替换，不以退化对照掩盖退化

E-020 中候选相对短训对照的 jerk 改善约 4%，但相对未更新模型恶化 109%，且 8/8 配对全部变差，因此不放行任何完整训练或默认值更新。目标审计确认候选历史与 GT 未来可产生 97.12° 单步转角；与此同时 GT 对照组也退化，须分离目标兼容性与共同适配因素。下一步先离线核验连续目标构造及稳定短程参照，不同时改动历史、学习率、优化器和所有损失。依据：[筛选负结果](records/2026-09-24-v5-generated-history-screen.md)。

## 2026-09-24 D-011：先隔离优化器状态，不直接推广目标延续或 BN 校准

E-021 证实目标相对旋转延续能消除朴素硬接的最大转角，但改变绝对姿态且不保证速度连续，不准直接生成训练标签。同一个首步梯度下，新 Adam 更新范数约为源状态的4.21倍、方向余弦0.473；这是风险定位，不是64步因果证明。BN-only 冻结权重对照中 jerk 仅+0.048%，未复现短训翻倍退化，故不据此冻结/替换生产 BN 层。下一步固定GT历史、LR、损失、数据与BN策略，只对比保留/重置Adam，保留未更新参照；不自动五轮或长训练。依据：[离线审计](records/2026-09-24-v5-offline-repair-audit.md)。

## 2026-09-25 D-012：停止沿短程权重堆叠方向放大训练

E-022 在同一四链双种子评分区确认：保留 E4 Adam 状态、扩展训练目标至512个，以及四倍手势时序权重均未让64次更新后相对未更新原模型的手臂段内 jerk 不退化。四倍权重虽让旋转误差下降，但手臂 jerk +155.96% 且全表情 MSE +24.37%。**否决这三个短训模型，不保存为默认/部署权重，不扩大到五轮、20或500轮。** 下一步先调查训练单步监督与实际ODE闭环质量的差距，选出单一机制修订后再按 smoke→有界pilot→同100窗口纯输出验证。依据：[E-022 完整记录](records/2026-09-24-v5-adam-state-screen.md)。

## 2026-09-25 D-013：手势隔离低学习率候选只进入视觉/广度复核

E-024b 的64步短筛和原五段100窗口纯输出平均动作指标均改善，且表情与原 E4 逐值相同；分支隔离避免了 E-024a 的嘴部退化。但100窗口中仍有2/5链旋转误差恶化，chain4手臂单帧峰值上升22.17%，chain1手臂速度降至0.813×GT。用户视觉反馈认为不自然的大角度急转明显改善、粉色候选更自然和更多样，但**抖动仍是主要问题**；进一步只读定位发现接缝和内部 jerk 均约为 GT 的2至3倍，显著反向的上臂运动远高于 GT。**保留隔离候选供残余抖动单变量筛选和多种子验证，不提升推理默认值、不据平均值启动5/20/500轮续训，也不声称根治。**[完整证据](records/2026-09-25-v5-low-lr-gesture-isolation.md)。

D-013 后续 E-025：将现有手势 jerk 损失单项乘四，在完全配对的64步筛选中仅使 jerk−0.805%，旋转误差反而+0.0148%，且幅度继续缩小；预先门槛失败。**否决简单提高该权重，不保存候选、不扩大到100窗口或训练轮数。**下一步查训练监督和自由采样高频运动的差距。[负结果](records/2026-09-25-v5-gesture-jerk-only-short-screen.md)。

D-013 后续 E-026：在 chain4 同音频独立随机起点的配对探针中，GT手势+表情前缀使姿态误差下降66.6%，但窗口内部 jerk 上升10.6%、仍近2×GT。**不把残余抖动归结为单纯的前缀误差，也不把真实前缀诊断当可部署推理。**该探针不是原100窗口视频的精确 RNG 回放，后续针对自由采样高频动力学需再次配对验证。[局部证据](records/2026-09-25-v5-chain4-history-probe.md)。

D-013 后续 E-027：粉色候选三段存档短筛输出的 RK4/50 采样精确重放均逐值一致，临近终点的手臂 `x̂_0` jerk 相对 `t=.22` 回升；其中两段高抖样本 RK4/100 与50步近乎相同。**不通过增加采样步数或临时 `x̂_0` 早停来冒充根治，也不把GT桥接误差低当成部署能力。**先做无更新速度场/训练桥接梯度审计，再决定是否有单变量短筛；默认模型和长训练门槛不变。[证据](records/2026-09-25-v5-gesture-ode-endpoint-trace.md)。

D-013 后续 E-028：八窗精确重放把 `x_t` 与 `x̂_0` 拆开后，**实际ODE状态的手臂jerk全部下降**，临时估计却全部在末段回升，故不得表述为“末段更新持续注入抖动”。两种子中段估计的姿态差异略低，但不足以证明早停不损失多样性；未做闭环推理，继续禁止提升早停为默认值。下一步限于无更新的低`t`训练/采样速度场审计。[证据](records/2026-09-25-v5-ode-panel8-cancellation.md)。

## 2026-09-25 D-014：低时间点补偿只获小幅收益，不越过短筛门槛

E-029 在粉色候选一批 train 数据上确认 `t=.02` 手势时序组梯度仅主预测的0.0525%，到`t=.5`为11.04%，但这不是唯一根因证据。E-030 固定 E-024b 的低LR/手势隔离/Adam/512目标/64步，只改变三项时序损失的有界时间系数；jerk对参照−2.7%、旋转误差−0.15%，表情逐值相同，但手臂幅度略收缩，且**未达预注册jerk至少−5%门槛**。否决该候选，不保存权重，不扩大100窗或5/20/500轮。接下来停止围绕现有时序项简单加权，优先无更新审计自由轨迹与端点一致性，之后才考虑不同训练机制。[梯度证据](records/2026-09-25-v5-candidate-low-t-gradient-audit.md)、[短筛结果](records/2026-09-25-v5-isolated-low-t-short-screen.md)。

## 2026-09-25 D-015：中途估计不是可直接发布的平滑解

E-031将粉色候选的40个存档验证窗口全部精确重放，最终输出相对`t=.22`临时估计只有平均1.10°手臂姿态差，却有手臂段内jerk约+42.3%、速度约+21.5%，高频增加集中在小臂与手；实际ODE状态本身仍在去噪，不应表述为末段“持续注入抖动”。中途估计数值更平稳，但动作速度低于最终约17.7%，且没有把它回灌到下一窗闭环或验证足够的多样性。**不改为早停推理，也不把它当模型根修复。**下一步先审计可训练的一致性目标与多样性/幅度约束，任何候选均须有界短筛与同口径纯输出验证。[40窗证据](records/2026-09-25-v5-ode-full40-endpoint-drift.md)。

## 2026-09-25 D-016：不使用自身端点估计作抖动教师

E-032在E-031同一40窗发现：最终输出相对`t=.22`临时估计的手臂速度误差+9.56%、jerk误差+30.97%（均40/40窗上升），但GT只有一种合理手势，不能直接把中途估计当作正确标签。现有训练已有GT导数监督，单纯加平滑权重曾失败。**不采用早期`x̂_0`、最终样本或相邻ODE状态的stop-gradient自蒸馏作为下一轮教师，不强迫marginal flow成为直线；训练和推理默认值不变。**先比较真实训练桥接与自由状态的低`t`场，再决定是否存在有独立目标、幅度与多样性护栏的短筛。[证据](records/2026-09-25-v5-endpoint-correction-alignment.md)。

## 2026-09-25 D-017：低时间点桥接误差成立，但不据此直接加训

E-033在原粉色候选40窗精确重放中，连续GT前缀桥接的归一化手势场残差`t=.50→.02`约`.454→.925`，40/40上升；生成历史与GT未来硬接不是唯一解释。但自由轨迹与GT桥接可因合理多样性分离，桥接场残差跨47关节，且按链看与抖动的关联不一致，**仍不能把低`t`监督不足写成已证实的手臂抖动根因**。不采用自蒸馏、早停、简单加权或直接64步/5/20/500轮。下一步先做臂部子集及train/val连续GT桥接的只读审计，再决定是否有独立目标和护栏的单变量短筛。[证据](records/2026-09-25-v5-bridge-free-low-t-field.md)。

## 2026-09-25 D-018：撤回低`t`逐样本场残差作为训练方向证据

E-034在源E4、粉色候选以及未被粉色64步短筛见过的train与validation小臂窗口上复核：逐样本场残差`t=.50→.02`均40/40升，但`.02`约0.959–0.992，已接近未训练`v=−x_t`参照约1.01。数学上在`t=0`，FM目标`ε−x_0`的独立高斯噪声不能从`x_0`辨认，确定性模型的逐通道期望平方误差下界为1。**因此E-033的残差翻倍不能作为低`t`模型缺陷、抖动根因或加大监督的依据；D-017的诊断方向由本决策取代。**保留原始数据，不启动新训练，不采用自蒸馏/早停/推理平滑冒充根修复。下一步转向同随机流的自由ODE实际状态与臂部高频演化，不用单一样本GT桥接目标残差排序候选。[更正证据](records/2026-09-25-v5-low-t-noise-null-correction.md)。

## 2026-09-25 D-019：否决直接改初始噪声先验，保留机制线索

E-035在原粉色候选40窗的自由ODE实际状态中发现手臂jerk沿采样单调下降，但最终39/40仍高于GT；同种子初始噪声与最终输出的手臂高频方向余弦0.774，交叉种子约−0.007。种子影响本属生成模型正常性质，不能仅凭相关性断言异常泄漏。E-036只改变8窗初始自由手势噪声的时间协方差，jerk下降38.9%且8/8改善，**但旋转误差+6.27%、速度达GT的1.73倍，预定保真/动态门槛失败**。不把此分布外先验写入默认采样器，不扩大100窗或启动训练。若进一步尝试训练机制，须先定义独立于自身生成抖动的真实数据目标及幅度/多样性/表情护栏，然后做有界、可证伪的筛选与闭环复验。[完整证据](records/2026-09-25-v5-free-state-noise-fingerprint.md)。

## 2026-09-25 D-020：按物理频带设计独立目标，暂不改训练源分布

E-037先纠正了训练缓存轴角与100窗导出Euler系数不可直接比较的口径，双表示还原后同一GT窗口最大差0.000157°。train/val真实手臂高频速度方差占比17.5%/18.9%，粉色纯输出为59.5%，高频RMS相对同val GT为2.19×且五链全部偏高；粉色低/中频方差却仅为GT的56%/84%。这支持**时间尺度失衡**，不支持对全部动作等比例限速或简单平滑的“根治”表述。E-036仅改推理初始噪声，未与白噪声训练源一致且已在保真/速度门槛失败。暂不改生产训练或采样器，不选新核、不启动试训。未来若提出相关源实验，训练与推理必须同分布，已知前缀/自由区必须来自同一源场，并通过烟测、预注册小预算对照、闭环质量和独立片段确认；既有500轮禁入继续有效。[证据](records/2026-09-25-v5-physical-motion-spectrum.md)。

## 2026-09-25 D-021：否决当前同分布AR(1)先验，不以手臂更稳掩盖手指和多样性退化

E-038按预注册完成同E-024b训练起点/数据/RNG/Adam/更新预算的手势源先验单变量短筛，训练与采样一致、条件前缀/自由区共享源场，旧模型与生产推理未改。手臂段内jerk−22.1%、8/8改善，但全47关节旋转MSE+14.0%，手臂速度−10.0%，双种子手臂姿态差−6.8%；表情不变。关节拆分发现主要手臂8关节误差−5.9%，36手指误差却+30.3%。**三项预定门槛失败，未保存权重；禁止直接推广100窗口、五轮或20/500轮，默认值保持。**不在同一八案例上调rho或换核；下一步需新留出片段、关节级保真/频谱与语义多样性护栏，不能用本轮失败候选做隐藏续训起点。[预注册与负结果](records/2026-09-25-v5-matched-temporal-prior-screen.md)。

## 2026-09-25 D-022：四链真实GT基线完成，确认集只准一次性使用

R-016结果盲选四链80窗经缓存/统计量/连续性复核，R-017只读GT的手臂与手指物理频带、动作幅度及段内/接缝；真实手指高频占比约32.1%，不能为平滑手臂统一削去手指动态。**在读取新候选输出前**冻结同链双种子配对的一次性确认门槛，必须同时守住手臂抖动收益、手指和躯干保真、低中频幅度、高频、两种子差异及视觉审阅；GT不是唯一语义动作。E-038已否决且无权重复活。下一步只允许在别的验证片段完成独立机制短筛，过关后才消耗该四链确认集；失败后不得在本集迭代调参，仍不放行100窗/5/20/500轮及默认值。[GT及冻结协议](records/2026-09-25-v5-independent-holdout-gt-and-gates.md)。

## 2026-09-25 D-023：先分解提交与前视梯度，不把静态支持域差异当根因

E-040绑定的v5代码/**真实checkpoint**表明条件时序损失已使用SO(3)局部角速度及高阶差分，不能再称缺失物理时序监督；速度、加速度、jerk各有14个自由端点，其中4个不提交前视因尾部/边界加权仅占本条件项`8/46=17.4%`，手臂/手指加权和各占48%。初版用旧E4配置得到的28.6%/17%/76.6%已撤回。10帧提交长度无法用单窗FFT刻画0–1Hz非零频带。**这只是目标支持域与评估域不一致的可检验机制，不足以证明前视损失致抖或直接删除它。**下一步仅对真实训练批次做零更新的提交/前视×手臂/手指损失及梯度方向/量级拆分，保留模型/优化器/RNG哈希；若无明确冲突，否决“提交区重权”方向，不启动64步或更多训练。若有冲突，先预注册单变量实验层短筛并避开R-016一次性确认链。[更正审计](records/2026-09-25-v5-commit-loss-support-audit.md)。

## 2026-09-25 D-024：真实批次未见臂/指提交与前视梯度冲突，否决直接重权短训

E-041绑定真实v5 E4 checkpoint，在两条train样本的一次前向和原损失下，零更新精确拆分提交/前视×臂/指/躯干。此前视占本批次时序损失14.7%；预定三层共享手势矩阵中，手臂提交/前视余弦为0.040–0.156、手指为0.023–0.181，均为弱正，未达到预定多层负向冲突条件。单批次不能证明前视项有益或排除别处/别批次冲突，但**不支持据此删除前视或启动提交区重权64步短训**；R-016留出确认集及100窗口均未使用，模型、checkpoint和默认值不变。下一步若继续，应先在独立训练批次/时间点复核，或审计不同机制，先定义可证伪门槛再动训练。[零更新审计](records/2026-09-25-v5-commit-lookahead-gradient-audit.md)。

## 2026-09-25 D-025：跨批/时间点复核继续否决前视梯度竞争短训

E-042在不读取R-016确认链、不训练的前提下，固定两组相隔较远train窗口与三个FM时间点。修正版6格中手臂、手指各18个层×格提交/前视梯度余弦最小为−.039/−.004，均未到预注册`≤−.05`；仅一批高`t`手臂轻微负向，另一批同`t`未复现。首轮驱动拦截范围错误及作废首格保留为审计痕迹，未改变样本、时间或门槛。**当前证据不支持通过删除前视、重权提交区或延长训练修抖动；默认模型/推理不变。**这不是对所有批次和完整优化器梯度的否定，也不能说明前视目标有益。下一步转向主FM监督与自由采样物理频谱失衡的独立机制审计，先有界、可证伪，再考虑任何新训练。[复核记录](records/2026-09-25-v5-commit-lookahead-gradient-replication.md)。

## 2026-09-25 D-026：确认低t辅助梯度弱，但不重试已失败的加权方向

E-043复用E-042六格，在三个预定共享手势矩阵中发现物理速度/加速度/jerk梯度相对主FM的中位范数比由`t=.02`的0.0426%升至`.22`的4.01%、`.80`的18.3%；与`x̂_0=x_t−t·v_θ`的局部缩放一致。主FM按归一化通道MSE监督14自由帧，没有显式物理频带目标；这**不证明**主FM目标本身错误或导致自由ODE抖动。E-030已经对低`t`时序项做同起点64步补偿，jerk只降2.7%、未过事先5%门槛且幅度略收缩。**不重复简单低t/jerk加权试训、不升级默认值、不启动长训练**。下一个只读问题改为训练桥接与真实自由ODE状态的跨帧耦合是否不足，先预定可证伪门槛；R-016保留。[二次分析](records/2026-09-25-v5-main-fm-physical-gradient-priority.md)、[既有短筛](records/2026-09-25-v5-isolated-low-t-short-screen.md)。

## 2026-09-25 D-027：未见自由状态特异的局部跨帧响应塌缩

E-044绑定粉色候选，在两条train窗口以同一初始噪声/前缀配对`t=.22`训练桥接和RK4/50真实自由状态。对L/RArm1在提交帧24/27的8个双幅度中心差分探针全部线性有效；自由/桥接的邻帧/本帧响应比中位`0.994`、范围`0.911–1.109`，无配对达到预设≤0.5门槛。**不以“自由状态跨帧耦合塌缩”作为当前结构重训依据**；这只否定两窗口、两关节、一时间点的强版本，不证明模型时间建模充分或用户看到的抖动已解决。继续封存R-016确认链，默认模型和推理不变。后续必须把自由轨迹的实际物理频带失衡与局部Jacobian区分，先提出独立观测量再决定是否有值得训练的机制。[原始证据](records/2026-09-25-v5-bridge-free-temporal-coupling.md)。

## 2026-09-25 D-028：确认窗口内部高频残留，不把单调去噪误作根治

E-045只读复用粉色已存档40个自由ODE窗口，SO(3)角速度`≥3 Hz`段内高频RMS从`t=1`到最终在40/40窗逐阶段下降，但最终仍35/40高于同窗GT，中位逐窗比`1.617×`；上臂36/40、小臂34/40。**高频残留不只由跨窗接缝构成，且实际状态并未在采样末段重新增抖。**10提交帧只有9个速度样本，不能据本频谱推0–1 Hz；E-037连续200帧才支持低/中频不足。该现象不识别噪声泄漏、权重或架构中的唯一原因，E-036/E-030等局部干预已失败。继续不启动训练或更改推理默认值，先确定是否存在能在现有20+10+4数据窗口中独立监督低频与高频且守住保真/多样性的机制；若没有，不再堆叠短筛。[物理频带证据](records/2026-09-25-v5-free-ode-physical-band-evolution.md)。

## 2026-09-25 D-029：不把34帧名义频率刻度误用为14帧自由区的训练目标

E-046绑定v5 E4 checkpoint的20已知+10提交+4前视及15FPS：全窗33个速度的FFT首bin为0.455Hz，但19个已知—已知速度固定；真正可变的14未来终点/10提交终点单独首bin为1.071/1.500Hz。全窗`.455/.909Hz`基限制到可变端点后相关度0.730/0.857，DC加两低频bin条件数6.51/14.21。**否决直接用完整34帧FFT的0–1Hz功率或相位MSE，宣称已给提交运动提供可靠的独立低频监督。**这不等于模型不能借助已知前缀延续慢动作，也不排除别的跨窗口目标。当前高频确实偏多，但高频一刀切会压制真实快速手指与动作多样性；E-025/E-030/E-038的负结果仍有效。下一步仅做数据/时间轴层面评估：能否把连续多窗纯输出与GT配对成足够长、可训练且不泄漏验证的监督单位；没有可行协议前不启动新短训或长训。[支持域审计](records/2026-09-25-v5-window-frequency-identifiability.md)。

## 2026-09-25 D-030：多窗GT数据可拼，不自动放行跨窗训练或音频改造

E-047的8条train链152对邻窗在主值轴角、表情、原始音频重叠区逐值一致，构成40个60帧GT单位；40个生成相关速度端点在15FPS的首非零bin为0.375Hz，提供比单窗更长的**数据支持域**。但逐窗HuBERT不能直接拼成同一特征时间轴；E-048按真实`BeatDataset`输入复核后，Mel中部近一致，插值HuBERT跨窗相对RMS差中位0.535、低于同窗相邻帧变化参照0.922，未达预定强窗依赖判据。**不因观测差异直接更换缓存或归因手势抖动。**

保持现有权重、推理默认值及100窗/5/20/500轮准入阻断。下一步若探索跨窗机制，先设计零更新、可复核的四窗真实滚动生成历史/条件序列契约与显存预算；确认可微展开、损失只监督提交帧且不把GT历史冒充可部署输出，再预注册小预算闭环、独立短筛及R-017保真/多样性/表情门槛。R-016四链一次性确认继续封存，不用作迭代调参。依据：[GT单位审计](records/2026-09-25-v5-multiwindow-training-unit-audit.md)、[真实音频条件审计](records/2026-09-25-v5-crosswindow-conditioning-consistency.md)。

## 2026-09-25 D-031：现有滚动采样不可微，拒绝直接追加四窗频谱损失

E-049核对真实v5 E4 20+10+4/RK4-50契约：帮助函数可从上一窗`[10:30]`取得带梯度的20帧前缀，但**实际**FM采样被`@torch.no_grad()`包裹，顺序入口显式`.detach()`；训练当前独立34帧窗口并锚定已知值，不能自动变为在线四窗可微监督。四窗全图约需800次速度场前向，非实测显存/耗时。checkpoint训练模式的`overlap_len=0`经顺序入口自动解析为20，不是推理未使用历史。每窗4帧前视仍丢弃，四窗局部单位的第四窗不能作为整段终窗额外放出20帧。

**不实现或启动所谓“直接对60帧输出加频谱损失”的短训/长训，不变现有权重和推理默认值。**下一步先只读比较全图反传、截断反传和离线历史三种互斥信息流的偏差、梯度可达性与预算；任何新机制须先证明训练/采样条件一致，通过单批次smoke、5轮pilot及同口径100窗纯输出，且按R-017保真/多样性/表情门槛审查；500轮仍需用户明确确认。R-016一次性确认链继续封存。[完整审计](records/2026-09-25-v5-rolling-four-window-graph-contract.md)。

## 2026-09-25 D-032：三种跨窗梯度路径都未达到训练准入

E-050只读比较真实当前策略的完整四窗ODE反传、窗间截断但四窗局部输出均可微、以及冻结教师历史。全图最接近部署信息流，但四窗RK4/50需800次场评估且无真实显存/耗时基准；截断图若仅反传末10帧，0.375/0.75Hz低频基在可微支持上的相关度0.901、条件数21.67，名义40帧目标退回单窗薄支持。若让四窗40个提交帧各自可微，则仍需约800次场评估，或无梯度生成加逐窗重放约1600次前向并验证数值一致。冻结教师最便宜，却不等于在线自身滚动；E-020原方案相对未更新模型jerk+109.46%，不复活。

**不选择任何方案进入训练，也不把数学支持审计称为自然度改善。**下一步仅允许有界零更新微测：一窗1–4个RK4步、固定随机流、比对无梯度/可微输出、检查目标梯度可达与真实显存/耗时，先证明采样器能安全保持纯输出契约；未过关不扩50步/四窗。任何后续候选仍需smoke→5轮pilot→同口径100窗纯输出门槛，500轮须用户明确确认，R-016确认集保持封存。[方案与证据](records/2026-09-25-v5-multiwindow-gradient-option-gate.md)。

## 2026-09-25 D-033：仅放行下一档零更新全参数显存审计，不放行训练

E-051在真实v5 E4 checkpoint与train单窗上用同一函数体绕开`no_grad`，1/2/4步RK4与原采样输出逐值相同，提交区探针目标对一个手势输出层权重和已知前缀均有非零有限梯度；4步GPU峰值allocated约945MiB。但其余参数全部冻结、没有Adam，且只是一窗条件续写与临时输出平方目标；不能以此宣称50步、四窗BPTT、SO(3)频谱目标或动作质量可行。v1漏测求导时间，v2补计时且逐档数值/显存一致。

下一档仅允许**零更新**审计同一train单窗的全参数1步、按显存门槛最多4步，记录完整梯度与峰值显存；若资源或梯度不合格即停。不启动64步适配、五轮、100窗或500轮，R-016确认链封存，模型/默认推理参数不变。[原始微测](records/2026-09-25-v5-differentiable-sampler-microprobe.md)。

## 2026-09-25 D-034：全参数单窗4步通过，只放行8/16步零更新显存测量

E-052用真实v5 E4 checkpoint/单条train窗确认：全552个参数张量的探针梯度有限非零，1/2/4步可微与原采样输出逐值相同，4步峰值allocated约1,786MiB。该结果证实短步数全参数图可工作，不等于50步或四窗；`autograd.grad`未分配Adam状态，也只对一个样本的临时192维输出平方目标求导。下一步先8步，仍满足65%进程显存上限、同随机流输出一致与≥1GiB余量时才考虑16步；任何异常或资源超门槛即停止。

**训练准入、默认推理与R-016确认链均不变。**不得以4步显存线性外推直接启动完整四窗目标、64步短训或5/20/500轮；后续若微测成功，仍需真实50步资源与跨窗生成/梯度支持审计、单批次smoke和纯输出质量门槛。[逐档证据](records/2026-09-25-v5-full-parameter-sampler-memory-gate.md)。

## 2026-09-25 D-035：8/16步通过，但50步单窗全图仍不满足安全余量预警

E-053在真实v5 E4/单条train窗上完成8→16步全参数零更新探针；原/可微采样逐值相同、552/552梯度有限非零，16步峰值allocated约3,371MiB。8→16步增量约132MiB/步，线性推算50步接近本机65%进程分配上限，未留出预设1,024MiB安全余量，且推算尚未加Adam或四窗图。**这不是50步实测，更不是“不可训练”的证明**，但足以否决从16步直接跳50步或启动短训。

下一档只允许同一train窗零更新24步，余量达标再到32步；若增长趋势继续逼近上限，先研究激活重算/伴随/更大显存的等价性与成本，不以只反传末窗替代完整40提交支持。R-016继续封存，权重、默认推理、64步适配及5/20/500轮不变。[资源扩展证据](records/2026-09-25-v5-full-parameter-extended-step-gate.md)。

## 2026-09-25 D-036：32步通过，但本机无重算50步不满足预设余量

E-054在同一v5 E4真实train窗完成全参数24→32步零更新测量：原/可微输出逐值相同、552/552梯度有限非零，32步峰值allocated`5,485 MiB`。24→32增长约`132.1 MiB/步`；若仅线性延伸到50步约`7,863 MiB`，本机65%进程上限约`7,983 MiB`，剩约`120 MiB`，不达`1,024 MiB`安全余量。这是成本预警而非50步实测、也未包含Adam/四窗，**据此阻断直接50步或短训**。

下一步只做零更新激活重算的等价性/显存测试：先在短步数配对核对原输出、全参数及前缀梯度，再决定是否扩步。不得牺牲四窗40提交帧的梯度支持来伪装跨窗低频目标；训练、默认模型和R-016确认链保持不变。[逐档结果](records/2026-09-25-v5-full-parameter-24-32-step-gate.md)。

## 2026-09-25 D-037：短步数重算等价，但共享模式标志阻断生产直接接入

E-055在同一真实v5 E4 train窗用非重入checkpoint完成1/4/8步零更新配对：原轨迹、552组参数梯度和已知前缀梯度差均为0；8步allocated由2,314.6降至1,324.6MiB，但求导由1.357增至3.007秒。第一次直接包整段模型在反向重算时因共享`opt`临时标志未复位而失败，探针采用`finally`恢复模式标志后才通过。故只放行**另行预注册的更长单窗零更新审计**，不把探针包装器直接接入生产训练；要先对生产模型做异常安全状态重构与等价回归，之后仍需真实50步、Adam、四窗目标及质量门槛。无重算50步的E-054风险仍有效。[完整记录](records/2026-09-25-v5-activation-recompute-equivalence.md)。

## 2026-09-25 D-038：50步单窗重算资源门槛通过，但训练及梯度等价仍未放行

E-056在同一v5 E4真实train窗完成16/32步普通/重算全参数配对，轨迹和552参数/前缀梯度差0，32步allocated`5,485→1,327MiB`，代价是求导`5.35→12.32`秒。E-057依照独立门槛只将**50步原始无梯度输出**与50步重算图比较，输出差0、552组探针梯度有限非零、重算allocated`1,328.86MiB`；没有创建50步普通反向图，故**没有50步梯度等价证据**。亦未包含Adam、batch>1、四窗40帧时序目标或验证集质量。生产模型临时改写共享`opt`的异常安全问题仍需修复并回归；此前不得将探针包装器直接用于训练。smoke→5轮→同口径100窗质量准入及R-016封存不变。[16/32步](records/2026-09-25-v5-activation-recompute-extended-gate.md)、[50步](records/2026-09-25-v5-activation-recompute-50-step-gate.md)。

## 2026-09-25 D-039：共享模式标志异常安全修复通过，但重算训练仍须单独准入

E-058用真实v5 E4权重和固定合成条件确认：普通`UniDiffuser.forward`输出及552参数/前缀梯度SHA-256在修复前后相同；修改前单次直接checkpoint虽有相同输出与梯度，却在反向后将`expCondition_gesture_only`遗留为`pred`，修改后恢复为`None`。生产代码仅把原计算体包在保存/`finally`恢复三项共享模式标志的外壳，state_dict不变，8项相关回归通过。**只放行下一步真实Adam/四窗40提交帧目标的零更新资源和梯度审计，不放行训练**；E-057仍没有50步普通反向图梯度配对。完整回归因重型导入未完成，不可写成已通过。[完整记录](records/2026-09-25-v5-mode-flag-exception-safety.md)。

## 2026-09-25 D-040：四窗1步图与Adam基数可测，手势单模态目标不放行

E-059确认真实E4 Adam状态552项/755步装载后模型+优化器GPU常驻`1,812MiB`，静态余量充足，但并不等于四窗训练峰值。E-060在train连续四窗、真实Adam占用、RK4每窗1步和完整跨窗checkpoint图上，四窗纯输出与原始无梯度滚动差0；四组10帧提交的低频SO(3)目标梯度非零，未提交4帧前视直接梯度0，第四窗目标向前三窗提交输出均有因果梯度；峰值`2,554MiB`。但预注册的552参数全非零门槛失败：表情专属`encoder_exp`的262项为零，其他290项非零且无非有限；手势专属目标与`expr_cond.detach()`信息流可解释该覆盖缺口。**保持STOPPED，不事后改判通过，更不按1步外推四窗RK4/50**。下一步仅能另行预注册手势SO(3)+表情原系数时序的双模态诊断目标，重测1步资源/全参数梯度；生产重算训练、短训和R-016均不放行。[Adam基数](records/2026-09-25-v5-adam-state-memory-gate.md)、[四窗失败门槛](records/2026-09-25-v5-four-window-one-step-gradient-gate.md)。

## 2026-09-25 D-041：双模态诊断修复梯度覆盖，不等于训练准入

E-061在与E-060相同的真实E4 Adam状态、train四连续窗、固定随机流和每窗RK4/1上，另立手势SO(3)+表情原系数速度低频等权**诊断**目标。四窗轨迹与原采样差0；四组提交及跨窗因果梯度非零、前视直接梯度0；552/552参数张量梯度有限非零。峰值allocated`2,554MiB`，距65%进程上限约`5,429MiB`，Adam步数`755→755`，无权重更新。E-060的表情262项零梯度仍按原手势专属目标记录为失败，不被本轮追认。**只放行独立预注册的四窗RK4/2→4零更新扩展，不放行生产新loss、短训、RK4/50、长训或默认值变更。**[完整门槛](records/2026-09-25-v5-four-window-dual-modal-one-step-gate.md)。

## 2026-09-25 D-042：四窗2/4步图通过，但仍不放行RK4/50或训练

E-062按预注册2→4顺序在真实E4 Adam状态和同四窗双模态诊断目标上完成零更新配对：两档四窗全输出差0、552/552参数梯度有限非零；4步64次场调用峰值allocated`2,633.81MiB`，距65%上限`5,349.17MiB`。Adam仍为755步，权重和默认值未改。**仅放行另立更长步数的资源与数值门槛**；不得以单窗50步/四窗4步分别通过，推断四窗50步、正式双模态loss、训练收敛或抖动改善。先冻结下一档的预算/停止规则，再决定是否运行；R-016保持封存。[2/4步证据](records/2026-09-25-v5-four-window-dual-modal-2-4-step-gate.md)。

## 2026-09-25 D-043：四窗8/16步通过，50步与训练仍需独立准入

E-063按8→16预注册顺序，在同真实E4 Adam状态及四窗双模态低频诊断目标上完成零更新配对；两档原采样/重算图四窗输出差0，552/552参数梯度有限非零。16步allocated峰值`2,952.98MiB`，距65%上限`5,030MiB`；图前向`14.20秒`、反向`53.43秒`，Adam保持755步且无更新。**只放行另立更长步数零更新安全门槛，不放行四窗RK4/50、生产新loss、短训或长训。** 单步耗时随场调用数增长，后续需同时核验显存和时间成本；R-016与默认推理不变。[完整结果](records/2026-09-25-v5-four-window-dual-modal-8-16-step-gate.md)。

## 2026-09-25 D-044：四窗32步资源通过，50步仍需实测且训练阻断

E-064在真实E4 Adam占用下按24→32顺序完成四窗双模态低频诊断零更新配对：两档无梯度原采样与重算图输出差0、552/552参数梯度有限非零；32步512次场调用，allocated峰值`3,378.54MiB`、距65%上限`4,604.43MiB`，图前向+反向`140.15秒`≤预定240秒。Adam保持755步、无权重更新。**只放行另立四窗RK4/50零更新安全门槛，不放行正式新loss、短训或长训**；也未构建四窗未重算反向图，不能声称其梯度逐值等价。R-016与默认推理保持封存。[完整结果](records/2026-09-25-v5-four-window-dual-modal-24-32-step-gate.md)。

## 2026-09-25 D-045：四窗50步零更新资源/梯度通过，训练质量准入仍阻断

E-065在真实E4 Adam755步占用、四个连续train窗和首窗GT前缀条件续写上，以人为等权的手势SO(3)+表情原系数低频**诊断**目标完成四窗RK4/50重算图；800次速度场调用，原无梯度采样与重算图四窗输出差0、552/552参数梯度有限非零、前视直接梯度0、跨窗回传可达。allocated峰值`3,857.30MiB`，距65%上限`4,125.67MiB`；图前向+反向`214.34秒`≤300秒。Adam及权重不变。**只放行拟用实际训练目标/历史契约的独立审计，不据此启动训练**：没有四窗未重算反向梯度逐值对照、优化器一步、batch>1、真实loss平衡或纯输出抖动质量证据。后续仍按单批次smoke→5 epochs→同口径100窗纯输出放行，R-016/默认值继续封存。[完整门槛](records/2026-09-25-v5-four-window-dual-modal-50-step-gate.md)。

## 2026-09-25 D-046：显存可行不等于时间可行，暂缓全频率四窗50步训练

E-066基于E-065同机实测的四窗RK4/50图`214.345秒/单位`及E-047**已核验**40个连续四窗train单位，按预注册仅算图前向+反向：40单位×5轮乐观投影`11.91小时`，超过8小时门槛；64次辅助更新约`3.81小时`。主FM、数据、优化器和验证尚未计入。38,468行若全能装成9,617组会更昂贵，但其全数据连续性**未核验**，不能用作实际epoch预测。**不启动每单位每轮都做四窗50步反传的5-epoch pilot，也不自动改用32步**；先验证低步数/稀疏代理相对50步的轨迹和目标梯度方向，再决定是否有可负担的正式loss与一步优化器smoke。E-065的50步单批次图通过仍有效，不追认训练准入。R-016和默认推理保持不变。[成本证据](records/2026-09-25-v5-four-window-training-cost-audit.md)。

## 2026-09-25 D-047：低步数轨迹近似通过，不能跳过梯度/跨链审计

E-067固定真实E4模型、同train四窗与同随机流，4/8/16/32步相对50步的40提交帧SO(3)物理旋转、表情原系数、手臂三频带及双模态诊断项均通过预设10%/P95 5°门槛；4步平均旋转差`0.582°`，50/4步纯采样耗时`27.44/2.11秒`。这是**单链、单种、首窗GT前缀的数值近似**，不是训练代理已成立。下一步只允许对成本最低4/8步与50步作同目标参数梯度方向零更新对照，再考虑跨链/种子确认；未过之前不改训练采样步数、loss或默认推理，也不启动优化器smoke/5轮。E-066完整50步每单位训练成本失败保持有效。[原始逐档结果](records/2026-09-25-v5-four-window-step-surrogate-trajectory-gate.md)。

## 2026-09-25 D-048：低步数梯度代理单链通过，正式训练继续阻断

E-068在同一GT前缀train四窗、一个随机种及临时等权双模态低频诊断目标上，4/8步相对50步的全552参数梯度余弦为`0.99563/0.99924`、范数比`0.95314/0.99369`；音频/表情/手势三组及已知前缀均通过预注册方向和范数门槛，图累计`154.25秒≤360秒`，Adam`755→755`、权重不变。**仅放行独立跨链/种子复核**；不把这条链的近似写成正式FM+时序loss的梯度等价，不调用优化器、不开5轮或长训，也不更改推理默认值。E-066完整50步全频率五轮的成本否决继续有效；复核后仍须先审正式loss与历史契约及有界优化器一步smoke。R-016保持封存。[预注册和原始结果](records/2026-09-25-v5-four-window-step-surrogate-gradient-gate.md)。

## 2026-09-25 D-049：4/8步梯度代理跨种子失守，停止该训练替代路径

E-069预定两条已核验train四窗×两新随机种，沿E-068同E4/Adam和临时双模态诊断目标逐格审4/8对50步。4步在首格train5000–5003/seed1207全参数余弦`0.839`、手势组`0.787`，未过；8步首格过，但同链seed3059全参数余弦`0.906`、范数`1.534×`，音频余弦`0.874`/范数`1.620×`及手势范数`1.564×`失守。依预注册停在两格，第二链未跑；**不能称4/8步已跨链/种子验证，也不以目标标量接近代替梯度安全**。E-068单链正结果保留其原范围，但4/8作为训练代理的当前门槛失败。不放宽阈值或自动扫16/32步，不启动优化器一步、5轮/长训或更换推理步数；下一步只读定位随机种依赖与正式loss/历史契约，另立独立预算后才能考虑新代理。E-066完整50步全频率成本否决、R-016封存继续有效。[负结果与原始JSON](records/2026-09-25-v5-four-window-step-surrogate-replication.md)。

## 2026-09-25 D-050：先定义增量目标，不能把采样步数当现有训练加速旋钮

E-070绑定v5 E4 checkpoint和当前训练/采样源码：正式训练对每个34帧GT窗口采一次FM时间、做一次速度场前向并计算主FM、物理时序、表情时序、top-k及x0项；四窗ODE低频等权目标仅为诊断探针，不在现有训练中。CPU同随机流微测证实`fm_sample_steps=4/8/50`时训练损失逐值相同、每档一次场调用。**不因E-068单链梯度接近而修改训练采样步数，也不因E-069代理失败而断言当前FM训练代码本身错误。** 若希望用40提交帧改善低频抖动，先冻结真正拟加入的四窗目标、历史条件、训练模式/BN、主FM梯度比与完整时间预算，再独立做零更新和一步安全门槛；E-066成本阻断、5轮→100窗纯输出质量门槛及R-016封存继续有效。推理默认值不变。[契约审计](records/2026-09-25-v5-formal-loss-versus-ode-proxy-contract.md)。

## 2026-09-25 D-051：四窗单次FM低频目标可计算，但不据此上权重

E-071把四个连续train窗口置于训练模式、GT派生20帧条件、同一噪声和固定FM时间，每档只调用一次联合速度场；未赋权40提交速度的SO(3)+表情低频误差对552/552参数可回传，图累计2.14秒、峰值2,626MiB，权重/BN buffer/Adam不变。但其对主FM全参数梯度L2比在`t=.02/.22/.80`分别仅`3.22e−8/1.89e−6/1.33e−5`，低高`t`约413倍；主辅方向余弦`.030/.088/.244`。**可计算不等于有效或安全**：不根据单链数值事后选极大系数、不开优化器一步/五轮，不把GT历史探针写成闭环ODE改善。下一步优先跨链/种子复核信号强度与手势幅度、手指、表情风险；正式增量目标和权重/训练频率仍未冻结。E-069 4/8步ODE代理否决、E-066完整50步成本阻断及R-016封存维持。[零更新证据](records/2026-09-25-v5-one-pass-four-window-lowband-probe.md)。

## 2026-09-25 D-052：跨链复现弱梯度，不用固定巨大系数补低t

E-072在两条已核验train链×两噪声种×三个固定FM时间的12档零更新探针中，四格均满足预定“`t=.02`未赋权低频/主FM梯度比`<1e−5`且`.80/.02≥10`”；实际低`t`比`2.00e−8–4.87e−8`，高/低倍率`425–850×`。batch4训练模式、GT派生历史、一次场调用路径资源可行（图累计5.78秒、峰值2,626MiB），但相对主FM的低`t`监督极弱；低`t`手指每元素输出梯度RMS为手臂`2.60–3.52×`，也不能忽略保真风险。**不选事后巨幅固定权重、不直接优化器一步或短训**；先同口径比较现有正式时序项梯度及设计手指/表情护栏。输出梯度RMS不等于实际受损，闭环推理质量未测。E-069低步数ODE代理否决、E-066完整50步成本阻断、R-016封存和默认推理不变。[逐格复核](records/2026-09-25-v5-one-pass-lowband-replication.md)。

## 2026-09-25 D-053：低频候选不是现有时序项的简单重复，但不据此放大系数

E-073在E-072同一2链×2种×3时间、真实E4训练模式前向下，把未赋权四窗低频项与当前正式时序公式作参数/提交输出梯度对照。各模态共同290参数项上的候选/正式范数比仅手势`5.33e−5–1.58e−4`、表情`7.44e−5–5.98e−4`，方向余弦分别`.022–.294`和`.004–.220`；低`t`候选手指/手臂输出梯度比`2.60–3.52×`，正式手势项`.31–.40×`。这表明候选很弱且施力分布不同，但**不证明能修复抖动，也不证明手指实际受损**。完整训练器导入/动态逐值镜像回归本轮未完成，正式项来自源码公式镜像和同一工具函数，证据等级据此限定。禁止用范数反推一个巨大权重、不开优化器/短训；下一步必须先冻结手指、表情、幅度与闭环抖动的定量保真护栏，再决定是否做动态镜像校验和一步更新门槛。E-066/E-069否决、R-016及推理默认值均不变。[同前向参照](records/2026-09-25-v5-lowband-versus-formal-temporal.md)。

## 2026-09-25 D-054：复用独立手势门槛，仅补双模态面部不退化规则

R-017/R-016已有结果盲选的四链和手臂、手指、幅度、频带及多样性门槛，不能因E-073候选低频梯度分布再重选数据或另造一套手势阈值。E-074在未读新候选输出前补充双模态表情规则：原系数全脸/嘴颌/上脸合并MSE≤粉色对照`1.02×`、`jawOpen`≤`1.05×`，逐链×种子的嘴颌MSE≤`1.10×`或小基线绝对容差；嘴颌与`jawOpen`速度比须保留动态，嘴颌段内/接缝jerk≤对照`1.10×`，明显越界率增量≤`0.005`。只读GT四链显示嘴颌速度RMS非零、缓存/归一化绑定通过；六项合成测试和原JSON复算通过。**这些只是日后独立短筛通过后的一次性确认门槛**，不是当前模型通过或新loss获批；评分函数尚未绑定真实候选输出，音唇同步仍须同音频去标签视频审阅。E-073完整训练器动态镜像核验未完成，权重/一步更新/五轮/500轮和推理默认均不放行。[表情护栏与GT](records/2026-09-25-v5-dual-modal-expression-guardrail.md)。

## 2026-09-25 D-055：正式时序公式镜像已核对，训练准入仍阻断

E-075从当前训练器源码AST提取`backward_G`等8个类内方法，在CPU合成的2种×3时间、20帧已知/14帧自由六格上，与E-073镜像同输入逐值核验。主FM及七项正式时序标量、对`x̂0`的输出梯度差均为0；首版测试夹具漏常量导致的STOP原始记录已保留，修正v2通过。这只闭合**被测公式级**镜像疑问，不等于真实E4参数梯度、更新后闭环质量或低频目标收益。下一步在独立train短筛数据上先冻结增量目标、时间/模态梯度预算及一次更新安全门槛；不得据此反推巨大系数或启动五轮/500轮训练。R-016/017/052独立手势与双模态表情保真门槛仅供短筛通过后一次性确认，不先读取候选结果；E-066/069阻断与推理默认值不变。[公式核验](records/2026-09-25-v5-formal-temporal-mirror-parity.md)。

## 2026-09-25 D-056：固定低频系数降优先级，不把诊断上界当训练权重

E-076在E-073封存的12格同模态参数组梯度上做离线压力测试：若要求高`t=.80`的候选梯度不超过主FM的`1%`且不超过现有正式时序的`5%`，固定系数上界分别为手势`260.34`、表情`84.34`；即便取上界，低`t=.02`最弱格对主FM仅`0.000530%`/`0.0000745%`。这两个预算是诊断假设，不是训练门槛；上界也**不是建议系数**。按预设`0.01%`低`t`筛选线，固定系数方案降优先级，不做一步更新/短训/长训。不能据此宣称时间调度目标有效或视觉抖动已改善；若继续探索，先在独立train链用新随机种零更新复核并冻结保真停止规则。R-016/017/052候选验证仍封存，默认推理不变。[算术复核](records/2026-09-25-v5-fixed-lowband-weight-feasibility.md)。

## 2026-09-25 D-057：新train索引复核弱信号，保持零更新准入

E-077在预先固定且与E-071/072/073不重叠的train`8000–8003`、`20000–20003`×新种`8191/16381`×三时间点复用同一零更新计算体，四格均重现低`t`未赋权合并辅助/主FM梯度比`<1e−5`及高/低≥10；实际低`t`为`2.93e−8–4.28e−8`，高/低`187–294×`，低`t`手指/手臂输出RMS`2.59–3.55×`。这支持D-056的固定系数低优先级判断，但倍率小于E-072，样本差异须保留；它不是正式时序参照、闭环生成或视觉保真测试。不得从E-076数学上界挑系数，也不因此做一步更新、短训或长训。下一步若探索时间/模态调度，先独立定义其数学目标、预算和停止规则；R-016/017/052候选验证与推理默认仍封存。[独立复核](records/2026-09-25-v5-independent-train-lowband-replication.md)。

## 2026-09-25 D-058：不复用已失败的有界时间补偿曲线训练低频项

E-078把E-030曾用的`w(t)=(.5/max(t,.1))²`（低`t`最大25×）只作算术乘到E-072/E-077封存梯度。两批在`t=.02`的同模态编码器候选/主FM比最大仅手势`1.26e−6`、表情`3.79e−7`，均低于事先`1e−4`诊断线；高低梯度倍率虽缩小，低`t`绝对作用仍极弱。E-030原正式时序项短筛也未达质量门槛，但其负结果不能直接转嫁到新低频目标。决定**不对这条既有有界曲线再做新低频项的一步更新或短训**；这不是“所有时间调度不可能”的结论。下一步须提出与简单重加权不同、与真实自由生成抖动相关且有可检验保真/成本预算的目标，否则暂停该低频路线。R-016/017/052确认链、E-066/069成本/代理阻断与推理默认值不变。[算术门槛](records/2026-09-25-v5-legacy-time-weight-lowband-gate.md)、[旧短筛负结果](records/2026-09-25-v5-isolated-low-t-short-screen.md)。

## 2026-09-25 D-059：噪声相关高频跨手臂、手指与躯干，否决全身一刀切抑制

E-079在E-035同一40个精确回放、零后处理窗口上补手指36和躯干3的SO(3) jerk噪声指纹，手臂8与旧结果逐值一致。手指本种子初噪→最终jerk余弦均值`0.564`、交叉种子`0.030`，`40/40`本种子更高，过预定描述门槛；手臂为`0.774/−0.007`、躯干为`0.856/−0.020`。这说明种子相关高频不只在手臂，但不证明错误噪声泄漏，单一GT也不是自然动作的唯一解。**不启动全身平滑、统一相关噪声或全身强一致性训练**；E-036相关噪声干预已在旋转保真/速度门槛失败。任何新机制须先证明能按关节/频带区分不自然高频与真实快速手指/身体动作，保护幅度、多样性、表情，且满足E-066/069资源/代理约束；在此之前不做优化器一步、短/长训或改推理默认。R-016/017/052留存。[分组扩展](records/2026-09-25-v5-finger-noise-fingerprint-extension.md)、[已有噪声干预负结果](records/2026-09-25-v5-free-state-noise-fingerprint.md)。

## 2026-09-25 D-060：五窗噪声频带未干净分离，接缝需单列

E-080把E-079同一40窗归档按4链×2种子拼成8条50帧纯输出，按SO(3)角速度分低`(0,1)`、中`[1,3)`、高`[3,7.5]Hz`。手臂本种子－交叉种子谱余弦差高频`0.673`、低频也达`0.371`，未满足预设“低频≤0.1”的干净分离条件；手指为`0.491/0.086`。同时模型四处提交接缝速度/段内RMS为手臂`2.086×`、手指`1.910×`，GT约`1.0×`，长窗高频包含明显接缝贡献。**不得把种子高频相关性当作可直接训练的纯段内噪声目标，也不放行统一频带抑制或一致性损失**。若继续，只允许先做段内/接缝分离的只读反证，并保持手指真实高频、手臂幅度、多样性、表情保真；R-016/017/052、E-066/069及默认推理不变。[频带与接缝报告](records/2026-09-25-v5-seed-frequency-separability.md)。

## 2026-09-25 D-061：段内高频现象仍在，但更强噪声机制准入失败

E-081在E-079/080同40个归档纯输出窗口内、完全排除相邻提交接缝后，手臂`≥3Hz`本种子－交叉种子谱余弦差均值`0.737`、`40/40`同向，最终/GT高频振幅比中位`1.617×`；单纯高于GT的`35/40`也与既有E-045方向一致。然而预先冻结的更强门槛要求`>1.2×GT`至少`30/40`，实际仅`27/40`，**不事后把1.0×阈值替换为通过**。手指高频本种子关联也明显，E-080手臂低频关联与接缝过强仍成立。由此只能说段内与接缝均值得继续区分，不能把种子相关性当错误噪声泄漏，更不能据此批准局部/全身噪声一致性loss、相关初噪声、一步优化器或短/长训。后续若无明确可微机制、目标支持域、手指/表情保真与成本预算，暂停该噪声抑制路线；R-016/017/052、E-066/069与默认推理不变。[段内逐窗核验](records/2026-09-25-v5-seam-free-highband-noise.md)。

## 2026-09-25 D-062：确认前缀条件分布差距，不把白噪声放大当根治

E-082把归一化欧拉导出的 v5 前缀误差与训练 `.02` 轴角扰动统一到 SO(3)：95 个重叠条件窗手臂误差 RMS `33.865°` 对扰动 `0.531–0.534°`，相邻残差相关 `0.979` 对约 `0`，且前缀与上一窗已提交帧逐值相同。确认条件来源有大幅、结构性的训练—推理分布差距；`6.1346` 欧拉归一 RMS **不得直接除以** `.02` 轴角噪声。E-019真实前缀仍有段内抖动，E-020生成历史硬接GT未来短训失败，因此不声称此差距是全部抖动唯一根因，不增加白噪声、不修改默认或启动训练。下一步仅允许先冻结模型/随机流的物理前缀介入与双模态护栏；R-016/017/052、E-066/069与既有训练阻断仍有效。[只读审计](records/2026-09-25-v5-prefix-physical-distribution.md)。

## 2026-09-25 D-063：历史偏差有局部因果作用，但前缀插值不作为修复

E-083在四个此前固定的 E-019 精确捕获上只把手势已知前缀沿 SO(3) 从 GT 推向原自身预测，冻结表情、音频、人物、权重和当前窗随机流。中点使四窗旋转 MSE 降`33.5–53.8%`、手臂段内 jerk 降`12.6–26.0%`，支持手势历史偏差的局部作用；但三窗中点 jerk 仍>各自 GT 的`6×`，两窗入口速度更高，Solomon中点虽jerk接近GT却速度明显不足。严格 bitwise 回放原门槛在当前运行态失败，v5按事先另写的`.001°`物理容差通过，不能称逐 bit 复现。**不将 oracle 前缀插值、扩大训练白噪声或生成历史硬接GT未来用于正式推理/训练**；不启动一步更新、五轮或500轮。下一步先有界设计连续目标及保真/速度/表情护栏，独立短筛通过后才谈分阶段训练。R-016/017/052、E-066/069阻断保持。[逐窗介入](records/2026-09-25-v5-physical-prefix-intervention.md)。

## 2026-09-25 D-064：渐进回接未同时满足边界和姿态门槛，不用作训练标签

E-084在E-020冻结的64个train历史上，先做E-021 SO(3)常数运输，再用唯一预定的三次smoothstep于20–33帧回接GT。入口P95 `8.917°` 与严格内部jerk `3.363` 过冻结门槛，但边界jerk `4.790>4.633`、提交姿态RMS `13.148°>10°` 失败；第33帧确回到GT，已知前缀与来源绑定通过。**否决该固定回接构造作为训练标签，不做事后调参、一步更新或短/长训**。晚段jerk事后均值近GT不改变失败判断。下一步只允许另立可检验的连续目标、保真/双模态和成本护栏，独立train样本离线筛查；无候选则暂停。R-016/017/052、E-066/069、现有推理默认不变。[完整记录](records/2026-09-25-v5-gradual-target-return-audit.md)。

## 2026-09-25 D-065：E-084失败跨链且涉及手指，不按事后筛链或只修小臂放行

E-085只读拆解E-084同64个train窗口；8/8链的提交姿态RMS均高于10°描述线，8/8链边界手臂jerk均高于各自GT。局部SO(3)平方姿态误差按8臂/36指分别占`48.00%/50.35%`；`LArm1/RArm1`的组内RMS最高，但手指风险不能忽略。逐窗50/64姿态>10°、61/64边界jerk>GT，这些窗口共享8条滚动历史、不是独立随机验证。**保留D-064的固定标签否决，不筛好链、不仅看小臂或事后放宽门槛**；若另立目标须同时检查手指、表情、幅度、边界与成本，并先用未参与本定位的train样本离线复核。当前不训练、不改默认或读取R-016候选结果。[分布定位](records/2026-09-25-v5-gradual-return-failure-map.md)。

## 2026-09-25 D-066：明确首帧几何取舍，但不宣称整体目标不可行

E-086在E-020同64个train续写窗上，以SO(3)三角不等式计算：若逐关节入口步长≤对应GT步长+5°，`279/512`手臂配对的首帧GT姿态误差下界>10°，64/64窗至少一臂关节受此约束。测地线构造数值达到下界，证明公式而非新目标质量。然而E-084用的是**整体手臂P95入口与全47关节×10帧姿态RMS**，放宽至该口径后的全提交姿态必要下界只有`2.251°<10°`，故**不能**把点位冲突写成整体目标不可能。决定停止对已否决E-084曲线做事后调参；若立新目标，必须显式说明对异常关节/动作幅度/手指/表情和jerk的取舍，并在独立train样本上预注册复核，仍不做一步更新或长训。R-016/017/052、E-066/069、推理默认维持。[几何下界与口径](records/2026-09-25-v5-entry-geodesic-bound.md)。

## 2026-09-25 D-067：当前边界监督未被掩码遗漏，不改权重冒险训练

E-087按本地v5的20+10+4配置核验正式训练器：速度/加速度/jerk首个自由终点导数分别在19/18/17，三者都覆盖19→20边界；各14个自由终点中首三项有效帧权重8、其余11项2，轻量源码函数回归1项通过。故目前**无证据把动作抖动归因于边界mask遗漏或权重落错帧**，不修改mask/权重，也不以静态测试放行训练。表情时序不使用手势帧加权是代码中的设计差异，不能未验证即当作bug或擅加权。下一步若继续应围绕GT扰动条件与滚动生成历史的分布/目标差异，先定义受E-086几何、E-074双模态和E-066/069成本约束的新机制；R-016/017/052和默认不变。[源码/测试核验](records/2026-09-25-v5-temporal-support-contract.md)。

## 2026-09-25 D-068：独立train纯推理重现入口张力，保留目标/训练阻断

E-088在与E-020无索引交集的train `8000/12000/28000`三短链纯推理，12续写窗中逐关节手臂入口≤GT步长+5°会令`56/96`配对首帧姿态下界>10°，`12/12`窗至少一处受限，与E-086同方向。E-083当前运行态重放及冻结源码指纹仅为旧E4**纯推理**绑定，不恢复原训练源码哈希；v1旧指纹STOP保留。按E-084整体口径放宽的必要姿态下界仅`3.578°<10°`，不能声称所有目标无解。决定继续否决固定回接标签，不做优化器一步/短长训、不改推理默认；这三链已被观察，未来新目标需另用未参与目标设计的train链预注册筛查。R-016/017/052独立验证与E-066/069成本/代理阻断仍有效。[原始证据与边界](records/2026-09-25-v5-independent-train-entry-replication.md)。

## 2026-09-25 D-069：固定单次GT路径无法可靠代理自由ODE边界，不据此短训

E-089以E-088同12个train续写窗口、相同原初噪和滚动前缀，固定`t=.5`单次FM训练式GT直线路径，对照完整RK4/50纯输出。原ODE窗配对重放逐值相同，但单次/ODE手臂边界jerk与首步速度的秩相关仅`.280/.056`，未达各自预定`.6`；速度典型量级误差也超过2倍。**否决该固定便宜代理作为新边界loss的一步优化器或短训依据**，不事后扫时间点替换失败结果。GT未来已进入代理`x_t`，本来就不等于自由ODE；此否决不覆盖所有代理机制。E-066/069成本和跨种子梯度阻断、E-074双模态保真、R-016/017/052、当前默认不变；若无新可计算且可复核的目标，则暂停训练路线。[零梯度试验](records/2026-09-25-v5-singlepass-boundary-proxy.md)。

## 2026-09-25 D-070：连续性新训练暂不放行，转入明确机制设计与论文证据整理

E-087排除明显边界mask漏帧；E-020硬接生成历史、E-021常数运输、E-084固定回接均未守住边界/姿态或短训质量；E-066全频率RK4/50超既定成本门槛，E-069低步梯度代理跨种子失败，E-089固定单次FM代理不预测完整ODE边界排序。E-086/088仅证明逐关节几何张力，**未证明整体目标无解**。因此当前没有可安全进入优化器一步或5-epoch pilot的机制，E4/推理默认/R-016/017/052均不变。下一步先提出不同于已失败构造的单一目标或计算机制，并按[准入路线](records/2026-09-25-v5-training-admission-roadmap.md)逐层筛查；没有可负担候选时转做论文证据与局限，不重复边缘代理探针。新500-epoch实验必须获得用户明确确认。

## 2026-09-26 D-071：眉毛减抖转向可见动态信息与训练—推理条件一致性

综合 [R-2026-09-26-009](records/2026-09-26-v5-brow-mechanism-decision.md)：E-119 的生成历史/训练噪声均值与形状差距为 254.12/22.46 倍；E-118 的 GT 眉毛历史有局部收益却损害 5/12 片幅度；E-122 否决“一律绝对高频过强”；E-125/126 发现当前随机源、生成历史及交互并存且选种子会压低幅度；E-115/120/123 的加步数、线性历史校正、入口 Hermite 均未过联合门槛。**不认定 Flow Matching 原理错误，也不认定单一根因**。停止在这些已见片段上选种子、平滑参数或重复修补；下一候选先证明推理可见输入能保住眉毛动态，再按入口/段内绝对高频与GT对齐误差、幅度、范围、保真和多样性逐项筛查。正式阈值、片段隔离和成本须在新结果可见前冻结；独立验证不参与选型。E4/默认值不变，D-070的训练 NO-GO 继续有效。

## 2026-09-26 D-072：否决当前非线性眉毛历史重建候选，保持输入门槛停止

[E-127](records/2026-09-26-v5-brow-dynamic-input-screen.md)在结果盲预留的32拟合/8检查train片上完成固定400步sidecar；原E14主模型零更新，阶段采样及189字段独立核验通过。七项冻结输入门槛仅合并动态幅度通过：候选位置MSE比原生成历史高15.53%、匹配三阶误差高44.48%，仅2/8片位置同时优于原历史和说话人常量，逐片幅度仅1/8片不退步，截断前越界19.55%>5%。**否决该固定非线性历史重建器**，不将它送进FM闭环、不按本8片调参或继续训练，不读取封存验证候选输出。此结果限定的是一个小sidecar、原FM已训练过的train片与已发生历史重建任务；不能推出所有状态机制或Flow Matching原理错误。D-071的条件分布风险判断与D-070训练NO-GO保持，下一假说须与此次重建机制有实质区别并另用新片结果盲准入。

## 2026-09-26 D-073：把E-127判为跨片迁移失败，不推断可见信息原理下界

[E-128](records/2026-09-26-v5-brow-fit-check-gap.md)对固定权重、固定片段做只读复盘：sidecar位置MSE由拟合`0.00331`至检查`0.03792`（11.47×），同时优于原历史/说话人常量的片数由32/32降至2/8；原生成历史位置MSE在检查反而更低（`0.04331→0.03282`）。拟合标准化后的mel/HuBERT极值裁剪比例在检查片未升高，但整体音频尺度仍有差异。决定保留D-072的输入门槛拒绝，不以训练集低损失翻案、不在已见八片调参；将结果表述为**该固定sidecar跨片迁移失败**。过拟合、录制会话差异和可见信息不足尚不能因果区分，不能据此宣布音频/历史无解或FM原理错误。若没有真正不同且可负担的条件一致机制，维持D-070的训练NO-GO并转向论文负结果整理。

## 2026-09-26 D-074：E9/E14续训终点均保留为开发证据，暂不晋升默认

[R-015只读复核](records/2026-09-26-v5-training-candidate-pareto-audit.md)确认同一已知五链上，E14后期降LR相对维持LR手臂段内jerk及姿态各`5/5`片改善，但全脸系数误差`0/5`片改善；相对E9起点也没有跨指标逐片全面胜出。七个事后描述指标上的全局Pareto关系不构成预注册质量门槛，且这五条链已反复用于开发。决定保留E9/E14权重与结果作为诊断，**不替换当前默认、不读取R-016/017/052封存候选输出选型、不因单项jerk下降追加训练**。D-070新机制训练NO-GO及D-072侧边候选否决保持；要重新进入确认，须先有不同机制并在新片段结果盲冻结联合质量与成本门槛。

## 2026-09-26 D-075：保留E14频谱局部收益，但维持联合模型不晋升

[E-129](records/2026-09-26-v5-late-lr-physical-spectrum.md)按E-037既定SO(3)物理频段复算E-095同五条已知开发链：E14降LR相对同预算维持LR的手臂绝对高频速度RMS在`5/5`链更低，合并`1.715→1.438°/帧`；相对共同E9起点仅`3/5`链更低，高频仍是GT合并值的`1.427×`。E9→降LR总速度`2.395→2.557°/帧`且低中频方差回升，单一“整体减速”解释不足；相对维持LR总速度确实下降，亦不能宣称独立高频机制已获证实。由于频谱含接缝、五链已反复使用且E14降LR全脸误差在五片均退化，**D-074不晋升默认、D-070训练NO-GO、封存候选保护均保持**。本项只是后验频段诊断，不设新阈值或从已见结果选赢家。

## 2026-09-26 D-076：接缝是集中残差，但不能只修接缝或据此放行续训

[E-130只读拆分](records/2026-09-26-v5-late-lr-jerk-support.md)把E-095同五条已知链的每链197个物理三阶差分位置分为接缝57和段内140，复现原E-095三类jerk/GT比值。E14降LR接缝/段内仍是GT的`2.026/1.406×`；占位置29%的接缝贡献相对GT超额平方jerk的`63.0%`，但五片的段内和接缝都高于对应GT。E9→降LR整体jerk改善较小，按平方能量分解的接缝份额虽为`93.3%`，两类逐片各仅`3/5`改善，不能将份额解释为单因或稳定疗效。决定将“接缝与段内必须共同过联合门槛”纳入下一机制设计边界，继续保持D-070训练NO-GO、D-074/075不晋升、封存候选保护；该后验支持集审计不设新准入阈值，也不等于E-129频谱的高频因果分解。

## 2026-09-26 D-077：五条开发链按四位说话人解释，不作五次独立确认

[E-131来源复核](records/2026-09-26-v5-known5-source-provenance.md)把固定起点`0/1000/2000/3000/4000`核对到五段不同原片，但前两段同属说话人0，共四位说话人。E14降LR相对同预算维持LR的手臂段内jerk/姿态/绝对高频在`4/4`位说话人方向较好，全脸误差在`0/4`位较好；相对共同E9，原`3/5`片改善在说话人层仅`2/4`，且手臂与全脸改善并非同两位。说话人均值仍只是已见开发数据的后验描述，不作为独立泛化或显著性检验。正文/图表统一标示“五片、四说话人”，D-074/075/076不晋升、D-070训练NO-GO与封存候选保护不变。

## 2026-09-26 D-078：仅冻结新连续性目标的结果盲筛查，不放行训练

[E-132](records/2026-09-26-v5-continuity-target-freeze.md)已从train元数据排除122条已见片并预留四位说话人各一fit/一check片；唯一候选是用生成历史与GT历史17–19帧偏差的一、二阶差分约束切空间五次校正，14帧后归零。候选会改变未来训练标签，且离线构造使用GT，只能先问目标是否在新train片上同时守住入口、接缝、段内、姿态、幅度、手指、全脸动态与范围；**尚无任何目标质量结果或模型新调用**。下阶段须先验证E4纯推理重放和检查点哈希，最多四fit片×四窗/300秒GPU/零更新；任一联合门槛失败即停，不开check或调曲线。即使fit通过，隔离check只作一次目标可行性复核，仍不等于推理可见、闭环可训练或自然度改善。D-070训练NO-GO、D-074–077不晋升与R-016/017/052封存保护保持。

## 2026-09-26 D-079：E-132五次离线连续目标fit失败，按冻结停机规则停止

[R-020](records/2026-09-26-v5-continuity-target-fit-screen.md)记录E4单窗严格重放通过、四fit片16窗/46.80秒纯推理及同条件四种对照。五次候选使合并手臂接缝/段内jerk达到GT的`1.21/1.07×`，却使入口P95、全关节与手指姿态、动作幅度、全脸误差、动态幅度和裁剪前范围失守；四片脸部RMSE均比E4更差。首次评估的表情终点恒等误报由float32取消误差造成，复用相同输出以双精度计算后消失，其他失败不变。依D-078预先规则，**E-132 FIT_FAIL_STOP**：不开四段check、不在fit上调多项式或阈值、不生成训练标签或启动训练、不晋升默认。此负结果限定于该GT依赖目标和四段已训练过的train片，不证明FM原理有缺陷或所有可见信息机制不可行。D-070、D-074–077与封存保护继续有效。

## 2026-09-26 D-080：把五次目标失败定位为历史导数边值放大，不作事后曲线修补

[E-133恒等式审计](records/2026-09-26-v5-continuity-target-derivative-gain.md)在E-132同四段fit输出上发现，五次目标提交区的全关节/表情历史一二阶导数合成修正RMS为`23.05°/0.2262`，超过末帧位置项的`15.42°/0.0927`；对应幅值逐关节/系数帧占优率`69.2%/70.5%`，四片均非零。精确重建误差`<4e−14`，没有SO(3)超过180°的主值绕回。由此可把**该特定目标**的姿态与脸部退化解释为14帧末端归零约束传播历史短时导数偏差；不能把各分量RMS解释成独立因果贡献，更不能证明FM基础原理错误。既有fit片不再用于删除导数项、缩短回归或调权重，四段check不打开；若无推理可见、结果盲且有联合质量/成本门槛的不同机制，转入论文负结果整理。D-070训练NO-GO和D-079停机保持。

## 2026-09-26 D-081：真实历史是条件诊断，不作为单项降抖方案

[E-134归档配对审计](records/2026-09-26-v5-history-mode-interaction.md)在E9和两个E14终点的同音频、同模型、同逐窗随机流下，显示自身历史相对真实历史使手臂姿态、手指姿态及全脸误差在五条已见链上均升高；但段内jerk差在不同终点变号，E9自身历史较低jerk还伴随速度与幅度更低。决定在论文中明确“历史条件失配是值得优先检查的机制，但**不是已经证实的唯一抖动根因**”，不以真实历史神谕替代部署条件，不因teacher段内jerk或低LR单项收益晋升模型。五片仅四说话人且反复用于开发；未进行新推理、训练或封存候选读取。D-070训练NO-GO、D-074不晋升及D-079停机保持；若有新的推理可见机制，仍先通过结果盲、联合质量与成本准入。

[E-135逐窗补充](records/2026-09-26-v5-history-gap-timeline.md)显示手臂模式差距在第二窗已各`5/5`片出现，而后段并不一致扩大；首窗自身已有明显无历史误差，脸部时间趋势也异质。D-081的“条件敏感、非唯一根因”口径保持，不将滚动次数当作可直接调参的单调漂移代理。

## 2026-09-26 D-082：保留无历史首窗路径，联合评价动态与保真

[E-136源码／归档审计](records/2026-09-26-v5-first-window-contract-and-seed.md)未发现E-095的训练无历史行与推理首窗有明显掩码分支错位；五份关键源码哈希一致、合成空掩码零场采样逐值一致。E-107旧四片train五种子首窗显示姿态误差、手臂三阶变化与幅度随片段／种子明显变化，且每片最低jerk种子都不是最低姿态误差种子。决定**不把首窗误差全归于历史滚动、不用GT挑最优种子、不据合成契约直接改损失或训练**。新候选须同时说明无历史初始化与后续自身历史条件，并在新片段按事前门槛联验姿态、动态幅度、接缝、段内、手指、全脸、多样性与成本。D-070训练NO-GO、D-079停机、默认模型和封存保护保持。

## 2026-09-26 D-083：下一机制须分层评价安静与活跃动作

[E-137已见四train源片复核](records/2026-09-26-v5-motion-activity-calibration.md)按每片GT手臂速度最低/最高五窗比较同时间生成：安静组速度及窗内幅度四片均高于GT，活跃组四片均低于GT，合并比为`1.615/0.456×`与`1.796/0.509×`；jerk合并`2.033/0.591×`但逐片活跃组三片低、一片高。决定以后若提出真正不同的推理可见机制，**在读取新片结果前**冻结安静／活跃分层的速度、幅度、jerk与保真联合报告，同时保留源片与说话人层级；不能只按全局jerk调候选。E-137分层用不可部署的GT，仅是离线诊断，不能当推理控制信号、模型选择门槛或自然度结论。四片已反复使用，D-070训练NO-GO、默认模型及封存保护保持。

## 2026-09-26 D-084：有界补齐E9全数据手势隔离对照

用户批准具体开训准入计划。选择[E-138](records/2026-09-26-v5-late-gesture-isolation-admission.md)检验E-095低LR收益在仅手势更新时能否保留、并逐值保护表情。既有E-024小批次退步保留，不把本次包装成新连续性loss。D-070对未经验证新机制和长训的NO-GO继续；本条窄范围允许恢复/零更新梯度门槛、丢弃单步通过后的唯一5轮全数据消融，硬预算和相对质量门槛在结果前冻结。不晋升默认、不自动扩轮或打开封存确认。

D-084执行结果：[E-138](records/2026-09-26-v5-late-gesture-isolation-admission.md)已完成唯一5轮、755更新及200终点窗，独立核验通过。表情全部逐值保持E9，手臂姿态/段内jerk/接缝均值改善；段内改善3.36%未达5%，另三片手指姿态及一片手臂/手指jerk超过退化上限。按冻结规则DEVELOPMENT_FAIL_STOP，不追加训练/晋升/读取封存确认。模态隔离的工程收益保留，不把它等同于联合质量已达标。

## 2026-09-26 D-085：基于手部定位限定一次场保持试训

用户批准定位后选单一改动再做五轮的计划。[E-139](records/2026-09-26-v5-hand-regression-localization.md)显示首窗并非新增手指误差的全部支持，窗内持续姿态偏移和片4000右腕动态应一并保护。决定仅在[E-140](records/2026-09-26-v5-hand-field-preservation.md)中，从原E9重开同数据／Adam／预算分支，新增冻结E9同输入手腕／手指场保持，保留E138表情隔离；不改变首窗比例，不做GT衔接标签，不改采样器。保持项单位强度及所有终点门槛事前固定，实际自身历史质量由完整RK4/50评价。

v2的首微批次原损失前向OOM发生于任何参数更新之前；允许一次明确的执行修复：v3冻结参考只在自身无梯度前向时常驻GPU，保持FP32、batch、RNG、公式、67%分配上限及8192MiB限额，扣除已用67.76秒，不扩大训练成本。再次资源失败或终点质量失败均停止，不调系数、扩轮或打开封存链。此有界准入不等于长训授权、候选晋升或历史失配根治。

## 2026-09-26 D-086：仅限原累计预算的一次分配器修复

E140 v4已按D-085停止：第217微批次反向OOM，108次部分更新未落盘且无终点质量输出。报错显示7.06GiB allocated和992MiB reserved-unallocated，考虑分配碎片，但不从此直接认定根因。为完成用户本轮授权的试训，明确修订D-085的执行停止边界：允许**一次**原生分配器`max_split_size_mb:64`执行修复，保持完整候选／batch／FP32／质量规则和显存上限；首217微批次必须与失败版本所有日志逐值一致。累计主运行剩余3221秒，新训练限额1600秒，连同此前约152.6秒失败训练仍在原训练预算内。未消费候选质量来调参，不将该工程修订用于推翻任何质量失败。若v5再遇资源、一致性或质量失败即停止，默认和封存保护不变。详情与官方依据见[E140记录](records/2026-09-26-v5-hand-field-preservation.md)。

D-086执行结果：v5的前217微批次损失、种子和更新计划与v4完全一致，但仍在第218个微批次反向OOM，停止时inactive-split约984MiB。按本条停止E140，不继续调整分配器、训练或采样；五轮未完成，资源结案为`RESOURCE_ADMISSION_FAIL_STOP`，质量为`NOT_EVALUATED_NO_ENDPOINT`。四版主运行共531.06秒；部分更新与smoke均未保存成候选终点。下一步若继续，应单独证明内存执行方案的数值等价与整轮可行性，不能把资源失败当成保持目标无效的证据。

## 2026-09-26 D-087：按用户提供的大显存服务器重开E140资源准入

用户在本地资源停止后提供48GB服务器，继续已批准的唯一5轮E140试训。允许从完整E9重开独立远程执行，保留原数据、批量、损失、系数、更新数和质量门槛；不承接108次未保存更新。重新冻结资源预算为24GiB allocated、训练1800秒、每模型评价900秒、总4200秒及外部4350秒看门狗。跨GPU旧逐位回放改为诊断，同服务器丢弃首步对照必须与新增项梯度精确相同，所有门槛使用重新生成的同服务器E9。历史E138只作跨硬件描述；无长训、默认晋升或封存授权。详见[远程方案及结果](records/2026-09-26-v5-hand-field-remote.md)。

D-087执行结果：完整5轮755更新耗时471.07秒，同服务器400窗评价及CPU核验通过，完整检查点和46份证据已回传。手臂段内jerk改善11.66%、姿态改善4.70%，表情逐值保持，但姿态未达5%、全局手指+2.01%、片4000手指+11.63%、片3000首窗手指+15.09%，合计4项门槛失败。按冻结规则DEVELOPMENT_FAIL_STOP，GPU已释放；不改阈值、扩轮或打开封存确认。资源问题已解除，后续须针对残余质量提出新假设。

## 2026-09-26 D-088：残余手指定位后仅准入零更新历史交叉诊断

用户要求继续推进E140失败后的定位。E141只复用已存输出，并检查全部五片；3254标量独立核验与两个原速视频完成。依据真实／自身历史分歧，准入一个固定的E142描述性诊断：全五片、固定偏移1/5/10/15/19、2权重×2历史，100窗/300秒上限，50窗必须精确重放；无训练更新、不读封存、不改原门槛。已完成149.20秒、50窗精确重放和200姿态标量独立复算，模型状态不变。固定旧历史时新权重在五片手指均改善；改用新历史使两代模型所选位置的五片合并误差均增加，但单位置有例外。

据此下一机制检查聚焦手指历史与其余手势历史的分离，保留无历史首窗的独立护栏；当前全部前缀交换尚不能区分跨关节作用。未准入新训练目标、系数调整、E140扩轮或长训，不把固定已存历史干预当部署修复或全轨迹根因证明。见[E141](records/2026-09-26-v5-hand-field-regression.md)、[E142](records/2026-09-26-v5-hand-history-factorial.md)。

## 2026-09-26 D-089：在本地拆分手指与其余关节历史

用户要求继续推进，沿D-088已明确的下一项做零更新诊断，不重开服务器。E143沿用E142全部五片、五偏移和两代模型，将36个指关节与其余11个关节的已存历史分别交叉；200个固定窗口加10个同机重复。全部旧/新完整历史控制在本机重算，跨设备归一化输出差上限事前固定1e-4，同机重复必须精确。资源上限为600秒、4GiB allocated、外部630秒；任一失败停止，不按结果重选窗口、调系数或追加训练。表情、源代码、检查点和模型状态保持，封存确认不读。

这只识别所测固定状态的条件响应。混合关节历史可能偏离真实联合分布，不能作为部署修复或全轨迹训练根因分摊；无历史首窗仍保留独立护栏。见[冻结设计与执行记录](records/2026-09-26-v5-hand-history-groups.md)。

D-089执行结果：本地210窗/510.30秒、峰值644.88MiB，100控制窗跨设备差≤1.848e-6、10同机窗精确重复，2020标量独立复算通过。E140片4000末窗四格手指姿态6.408/19.388/8.895/20.236°，E9方向相同；手指自身历史影响更大，其余关节亦有作用。旧/旧末窗幅度仅0.384×GT，不能按姿态单项选择历史。下一项先在未参与这些诊断的训练源片段核对真实生成手指历史偏移/时间变化与目标兼容性，再冻结候选及梯度/成本检查；E140不扩轮，首窗护栏、默认和封存保护不变。

## 2026-09-26 D-090：下一训练条件先检查新诊断源片的真实手指历史

承接D-089，用户继续推进后，仅准入E144分布与目标兼容性诊断。按元数据排除134条既有诊断或预留源片，四位说话人各一条诊断、一条保留；原FM训练过这些数据，不能称为模型泛化验证。仅诊断四片可读取标签并滚动，保留四片不读。E9/E140共128个新窗口和10个已知精确重放，主运行480秒/4GiB、外部510秒、零更新；预先固定窗均值/时间变化、原`.02`噪声尺度、纯输出多指标和硬接GT未来接缝检查。不因输入失配直接放大噪声、使用GT历史部署或启动训练。见[协议与记录](records/2026-09-26-v5-hand-history-distribution.md)。

D-090执行结果：本地424.29秒、峰值644.88MiB，128新窗和10已知精确重放、3562标量及60音频边通过；源片选择独立重算，四保留片未读。E9/E140手指历史均值能量73.30%/72.10%，归一化均值误差为原噪声234.65/214.29倍、形状30.36/30.21倍；直接匹配均值的IID放大将使形状噪声超过实测约7.73/7.09倍。硬接GT未来的手指接缝jerk为6.016/5.834×GT，原生成为1.975/1.473×。下一项先做单一结构化手指历史条件候选的离线目标设计与兼容性检查，再冻结梯度/成本和联合验收；当前无可开训的新目标。保留E140两片姿态退化、速度/幅度进一步不足及原首窗失败，不撤销既有质量停止。

## 2026-09-26 D-091：有界手指残差目标未过动态护栏，不进入拟合

E145先冻结一个半幅、10°上限的逐指关节静态左旋转标签，在实际生成未来上施加固定包络；输入契约只允许音频/说话人、实际历史及FM提案，GT仅作离线标签。目标固定有历史窗前三个自由帧、复制所有非手指通道；首窗恒定旋转保持相对动态。此阶段只筛查标签，不实现或训练残差头，也不把GT标签变成推理后处理。

CPU4.83秒与独立40指标面板/旋转构造复算通过。E9/E140后续姿态降低9.72%/9.87%、接缝保持，但局部速度/幅度分别5/151、1/151项失败；E140右手幅度的绝对对数距离增量0.05428虽接近0.05上限，仍按预定门槛停止，不事后放宽。不进入拟合、梯度/成本或新训练，不调整本候选半幅、截幅和包络后重测相同四片。下一机制须同时审查姿态残差、逐侧活动和自身反馈一致性；四条保留train片保持未读，E140既有失败、默认与封存保护不变。完整证据见[E145记录](records/2026-09-26-v5-hand-residual-target.md)。

## 2026-09-26 D-092：候选自身反馈准入先检查真实提交轨迹身份

E146限定E145的“接缝保持”为单窗离线指标：旧标签各60/60交接的next0:20与prev10:30不一致，直接拼接提交帧使手指接缝jerk增加43.92%/62.07%，全序列增加18.45%/26.08%。GT及两代原模型滚动通过，因此不将此写成生产拼接bug。CPU9.07秒、21组面板/7944数值元素独立复算与7项回归通过。

以后宣称候选自身历史滚动前，必须先通过`assets/v5_committed_sequence_audit.py::require_self_history`或等价身份检查，排除前视帧，按真实提交时间轴同时报告全序列、窗内和跨窗质量。身份通过本身不证明模型确实运行或质量改善；局部诊断允许不一致输入，但必须明确标记。新机制先定义跨窗状态保留及下一窗实际输入，再复用已有多窗梯度/成本证据冻结必要的新检查；不修改E145标签/参数、放宽活动门槛或读取四保留片。零新推理/训练，没有正式训练准入。见[E146完整记录](records/2026-09-26-v5-hand-residual-sequence.md)。

## 2026-09-26 D-093：先恢复官方完整基线，限定硬前缀检查的适用范围

用户追问原文方法是否可用后，复核论文3.4/3.5与官方FOPPAS实现。当前FM的显式20帧历史、RK4/50、四前视和关闭融合不等价于原版扩散采样；其试训/标签失败不能作为原方法失败的证据。下一项优先官方权重/统计/源码身份核验及有界完整推理准备，暂停继续设计残差标签；不自动下载大权重、开启长训或封存评估。

对D-092作范围澄清：`require_self_history`适用于当前20+10+4硬前缀协议。官方FOPPAS先不提交尾部重叠，允许下一窗在该区域采样融合；必须检查未提交/已提交所有权、条件来源和最终时间轴，而不能要求融合后的重叠逐值等于上一窗尾部。完整原版要保留其内置融合，关闭融合属于另列消融。E145既有失败不变，原版效果待同口径验证。见[来源及基线恢复顺序](records/2026-09-26-original-diffsheg-method-review.md)。

## 2026-09-26 D-094：官方权重已恢复，转向有界同物理帧质量对照

用户在D-093方法核对后要求继续推进，本轮落实官方BEAT成员的有界下载和本地推理：来源、42文件隔离、原统计、epoch999权重均完成；18窗/42.53秒、两种子重放及独立CPU/视频核验通过。6个未用的投影参数按精确白名单处理，实际计算图全匹配。没有重训、改生产默认、操作服务器或读取封存输出。

官方自定义入口的22.05k实际波形/16k声明不一致已单列原配方和16k修正分支，保留原生FOPPAS融合，未把输入修正混称原封不动复现。两分支还存在极小Mel重采样差异，不冒充单独HuBERT数值消融。无配对GT，运行通过及输出差异都不等于自然度、保真或减抖提升。

下一项先在已开放诊断片核验共同音频、说话人、GT布局与时间轴，冻结有界官方vsFM的物理帧对照；模型各用正确统计/表示及原生推进规则，联合报告多指标。暂停残差标签迭代，不先重训1000轮、不自动扩大到全验证或长训，封存/保留片仍不可用于选版本。见[E147证据](records/2026-09-26-official-diffsheg-baseline-smoke.md)。

## 2026-09-26 D-095：原版/FM比较必须前置验证说话人条件覆盖

E148已完成四开放train片×两种子×三模型的共同180帧诊断，新增188窗含12重放、复用128窗；源波形/动作/表情、2247336数值元素及两段12秒视频核验通过。随后因说话人间分层进行只读checkpoint审计：官方两个pid输入模块的Adam二阶矩仅ID2/4/6/8非零，E9仅1/2/3/4非零，所有optimizer参数对应形状通过且weight_decay=0。非零是保存的梯度更新证据，零不能冒充作者完整训练数据清单；具体clip归属仍未知。

保留四片全结果，但不据其池化平均否定官方方法或判定公平已学习身份质量。共同ID2/4的事后探索中，原版手臂动态、幅度和表情有优势，也有高于E140的手臂姿态误差及手指少动，不能只看低jerk。E140原拒绝不撤销。此次子集在结果后确定，必须明确标注，不包装成预注册成功或最终主表。

后续同类比较先调用`assets/audit_official_diffsheg_speakers.py::require_shared_speakers`，再在其他已开放共同身份片上冻结小预算前瞻复核；保留原生FOPPAS融合，使用各自匹配统计及相同物理评价帧。零训练更新、未改默认、未用服务器或读取封存/保留片；不由本次结果自动准入长训。见[E148全部证据](records/2026-09-26-official-fm-paired-diagnostic.md)。

## 2026-09-27 D-096：保留官方比较基线，优先定位窗内翻转，不把局部优势当整体准入

E149在推理前使用共同身份门槛，并从已开放E127 fit池按固定哈希选另外两片Scott/Lawrence，冻结两种子、同物理帧及三个方向规则。158个调用窗、1123724数值元素与4260独立矩阵指标、两段12秒视频完成。原版相对E9的手臂/手指姿态和表情明显改善；手臂jerk、表情方向通过描述性规则，幅度仅2/4对改善，未达到3/4，故`NOT_ALL_THREE_REPLICATED`。不能用结果后阈值调整改判通过。

原版手指幅度仅0.645×GT，右手0.525×GT；Lawrence种子244123手臂jerk3.806×GT高于E9的2.346×GT。结果后只读定位确认源帧238→239的左前臂存在160.428°真实旋转跳变，处于官方同一窗口内部；主表共同边界包含FM边界，不能把该峰直接归因为原版提交接缝。原因尚未确定，下一项先检查原始窗口、表示/反归一化和采样阶段，再冻结必要的有界重放，不先加平滑或盲目续训。

原版保留为主要比较基线；不切默认、不晋升E140、不扩大训练，不读取封存/保留片。两条已开放训练片和两个种子不构成最终泛化或成品质量验收，服务器无需为本轮开启。完整规则、收益、例外及原速视频见[E149记录](records/2026-09-27-official-shared-speaker-replication.md)。

## 2026-09-27 D-097：翻转在去噪估计中已存在，下一步区分采样路径影响

E150固定E149起点120窗口、两个原种子和两行batch，以各自已存前窗尾部作为历史；普通与观察器共8窗全部精确复现归档，RNG和模型状态保持，12.906秒、2319360公式/状态元素核验通过。坏种子最终`pred_xstart`中即有160.428°左前臂相邻旋转，好种子同位置0.379°，最终未知区sample与x0逐值相同；原统计/解码/提交也均核验，因此不能继续将这个峰归因为最后拼接或融合的直接错误。

原轴角转换确有四元数符号分支不连续：合成−89.9°→−90.1°被写成−89.9°→269.9°，但物理变化仅0.2°。这不证明它导致本次真实160°翻转；对最终结果做等价主值重表达仍保留160°，不能当修复。坏种子在末轮回加噪前也已79°，所以观察到回加噪后178°不等于关闭重采样就会成功。

下一项仅冻结一个有界机制对照：从相同末轮状态/前缀和可复现随机状态出发，比较原生重采样分支与直接收尾；保留两种子/两身份及完整物理指标，不按已见坏点搜索系数或选择最佳中间输出。本轮未执行反事实，无默认变更、质量晋升或训练准入。官方继续作基线，封存/保留输出未读，服务器无需开启。见[E150完整证据](records/2026-09-27-official-jump-denoising-trace.md)。

## 2026-09-27 D-098：关闭末轮直接收尾候选，停止异常诊断支线并交付论文证据

E151在恢复同一末轮潜变量、前缀和RNG后，对比原生重采样与直接最后去噪，下一窗分别使用自身新历史生成。原分支精确复现，172次网络batch调用/15.359秒；目标跳角160.428°→67.285°，但受影响区最大仍79.878°且位置移动，Scott伴随片段、Lawrence手指接缝等动态退化。257项相关工程检查48项失败，1347403数值元素及全部规则独立复算一致，判定`CANDIDATE_FAIL_CLOSE_BRANCH`，不按单点收益翻案。

该干预同时改变回加噪与额外去噪次数，只能支持当前固定状态的路径影响；不是全程关闭重采样、旧表示根因证明或FM创新。关闭这个候选及此次异常诊断支线，不在同一批状态搜索种子、循环数、阈值或中间输出。官方继续为主要比较基线，E9为FM研究基线，E140维持已拒；零训练、默认变更和服务器操作，封存/保留片未读。

本轮同时交付[实验结果](records/2026-09-27-official-final-resampling-counterfactual.md)、[研究路线与角色](records/2026-09-27-research-route-decision.md)和[可评审的论文结果、讨论与CPU复核入口](records/2026-09-27-evidence-bounded-results-discussion.md)。后续先整合正文并统一质量/效率/泛化主张；新FM训练机制需另有具体假设、固定预算和联合验收提案，当前尚无获准候选，不能据服务器可用自动长训。

## 2026-09-27 D-099：按用户要求回到训练底层，先统一条件/选模，再检验真实终点监督

E152重新核对当前E9/E140的实际路径，三项CPU审计确认：训练逐短窗与custom全段/约20秒块的音频归一化/编码范围不同，端点插值不遵守HuBERT卷积时间格点；通用best只依据GT前缀短窗姿态等有限输入，部署滚动/表情/动态护栏缺席；面部统计缺等同轴角的身份校验。当前面部mean/std逐值正确，FM目标方向、x0重建及前缀/导数mask没有发现明显错误。不能把契约风险误报为当前全模型质量的唯一根因，E9/E140专用联合门槛仍有效。

执行顺序改为：先交付共享、版本化音频条件接口、说话人/统计身份与部署选模契约；现有权重的legacy配方和新时间戳有限上下文版本分开。随后审一个保留主CFM、稀疏真实RK4/50终点及自身历史序列的辅助训练候选。E065完整四窗图已经通过，E066只否决旧机器密集排程，E069否决低步数代理；新候选尚需冷启动/自身历史、正式目标、梯度与实测成本检查，不能直接由大显存启动训练。

见[底层审计](records/2026-09-27-training-foundation-audit.md)及[具体训练提案](records/2026-09-27-sparse-rollout-training-proposal.md)。本轮未修改核心训练/推理默认、生成新模型输出或执行优化器；E151支线仍关闭，独立论文结果稿保留。阶段0协议及损失权重/频率尚未冻结，训练状态不因审计完成而晋升。

## 状态约定


- `候选，未冻结`：可以继续验证，不能写成默认实现或论文最终结论。
- `已冻结`：当前流程必须遵守；变更时新增决策或明确更新本条并附证据。
- `已废弃`：保留历史原因，但不再用于当前实现或正文。
