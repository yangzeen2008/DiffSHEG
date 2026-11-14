# C-010 结果与讨论 v81：零均值条件扰动不是普遍非负的敏感度惩罚

2026-11-09，完成[v80](2026-11-09-c010-results-discussion-draft-v80.md)唯一后续。**H_ZERO_MEAN_NOISE_ALWAYS_NONNEGATIVE_SENSITIVITY_PENALTY=false：平方场误差的局部变化含非负Jacobian项，也含符号不定的“预测误差×接收器曲率”。一个保留原九项及192通道分母的手工反例使总目标严格下降，尽管中心一阶条件敏感度为零。** 这是一般条件场/原目标泛函反例；实际E9、FP32、训练和动作质量未测。0载荷/模型/AD/模拟/远端/更新/新预算，v79 STOP不重开。

## 固定干预与原目标

固定参数、桥X_G、原生预测自由E条件C、E输出、共享音频、known provided U/mask、标签、sem、统计及随机状态。概念上只给G读到的自由E加eta=sigma xi，Pxi=xi、E[xi]=0，xi有界且独立于本次固定case；不把G梯度回传E，不把clean target加donor残差冒称native扰动。原FM1000、gesture vel1000/tail250/acc500/jerk100、expression vel1000/acc500/jerk100及x0 Huber100全保留。

再次核验冻结model/Flow/prefix/trainer/config，并从原ZIP按字节取得temporal_training和training_safety源码，只做AST/文本。原FM分母192、expr_weight1；tail取有效angular-vector平方误差的top-k均值；Huber是smooth_l1(target/0.1,prediction/0.1)×0.1，且sem权重在其前；角速度来自相邻旋转的相对矩阵转axis-angle，再作差分。无模块import、数组或父权重读取。[源证书](../../logs/c010_native_condition_objective_curvature_JSON_20261109_v1/source_certificate.json)。

## 二阶展开及其条件

令L(C)为原九项总标量。在覆盖扰动完整支撑的邻域内，若旋转/chart和tail选择分支固定、远离Huber二阶转折，且L有三阶连续导数及其有界常数M3，则

E[L(C+sigma xi)]−L(C) = sigma²/2 · tr(Sigma H_C L) + R3，

|R3| ≤ M3 sigma³ E||xi||³/6，Sigma=Cov(xi)。

对称xi加四阶有界光滑性时，奇数阶抵消，余项可界为M4 sigma⁴ E||xi||⁴/24。零均值只消去一阶项，没有令Hessian半正定，也没有给有限sigma处的误差符号保证。

单看固定目标的平方场项，令r=f_G(C)−V_G、W为固定半正定权重、J为条件值Jacobian，则其二阶系数为

tr(W J Sigma Jᵀ) + Σ_k (Wr)_k tr(Sigma H f_G,k)。

第一项非负，第二项随误差与接收器曲率改变符号。原detach阻断的是特定参数反传通路，不消除G函数值对C的曲率。以上只是手工导数，没有执行网络AD或估计实际Hessian。[局部展开](../../logs/c010_native_condition_objective_curvature_JSON_20261109_v1/local_expansion.json)。

仿射接收器配固定凸二次输出loss是可得精确非负增量的特殊情形；单平方项在中心残差为零时，首个二阶项也为半正定。若原九项全部恰为零，非负总loss当然不能再下降，但这不证明任意非零误差点的凸性或统一扰动半径。

## 保留完整九项的负变化反例

取训练mask族允许的一个34帧无prefix情形K=0（原unconditional_probability=0.2），所有192维归一化标签B=0，sem给常数w=1+sem>0。固定0<t<1及s=t，任意Gaussian桥端点Z给X=tZ、V=Z；这是符号构造，没有抽Z或运行模拟，也不声称真实缓存存在这一静止记录。

E场取X_E/t，使原E端点及native C都为0。G只读取一个自由E条件坐标c，在一个gesture坐标上令g(c)=b−a c²，a>0、0<b<delta/w、delta=0.1。定义一般G场f_G=(X_G−g(c)q_G)/t，q_G为该坐标单位方向并在34帧复制，便得到每帧恒定的预测G端点g(c)q_G。没有假称实际UniDiffuser或E9精确实现这个场。

目标与预测各自在运动帧轴上恒定，经原AA均值/尺度变换后的姿态也分别静止，故gesture vel/tail/acc/jerk均为0；E输出不动，expression三项同为0。Huber留在原二次区间，只余FM与x0项，原总目标恰为

L9(c)=A g(c)²，A=1000/(192t²)+100w²/(2delta·192)>0。

对这个条件坐标施加独立对称±sigma扰动，0<a sigma²<b，则精确地

E[L9(eta)]−L9(0)=A(−2ab sigma²+a² sigma⁴)<0。

同时g′(0)=0、g″(0)=−2a；非负的一阶Jacobian平方项为零，下降来自残差曲率。没有移除、降权或另换九项，也不依赖某项负loss。[完整反例](../../logs/c010_native_condition_objective_curvature_JSON_20261109_v1/full_nine_negative_counterexample.json)。它只反驳通用“必为非负敏感度惩罚”的解释，不证明当前known20桥、有限网络或部署动作具有该行为，静态坐标误差更不是实际抖动根因。

## 非光滑分支与信号保留风险

tail的排序支撑不可省略。并列边界的局部例h(c)=max{(d+c)²,(d−c)²}=d²+2d|c|+c²，d>0；对称±sigma仍给2d sigma+sigma²，首阶量级不被零均值消除。它是选择分支反例，不是说真实tail已发生并列；推广到top-k可在其余条目严格排序下考察边界两项。

原Huber h_delta(r)在|r|≤delta时为r²/(2delta)，外侧为|r|−delta/2。在r=delta且0<sigma<delta处，对称扰动平均增量是sigma²/(4delta)；该点C1但无唯一二阶导数，不能套普通C3余项。sem加权把原始残差转折移至delta/w。旋转相对矩阵转axis-angle亦须核对具体局部分支，不能凭loss名称假设全域光滑；本轮不推断E9实际触及何种分支。

即便处于非负Jacobian惩罚的简单情形，信号衰减仍是可能代价。手工标量模型中，clean条件u均值0、方差v>0，目标y=u；给输入加独立零均值方差s²噪声，线性接收器beta的风险为(beta−1)²v+beta²s²，最优beta=v/(v+s²)<1。相同噪声部署下这可有益，clean部署时却缩小坐标响应并产生正误差。它不是当前九项最优解、物理幅度测量或协调评分，不能据此宣称实际G已忽略E。[分支与信号代价](../../logs/c010_native_condition_objective_curvature_JSON_20261109_v1/nonsmooth_and_signal_tradeoff.json)。

## 收益、未知、成本与唯一下一

本轮排除了“独立零均值增强只是非负敏感度正则”的普遍解释，并给出全九项的严格反例、适用分支/余项条件和清洁信号衰减的风险。没有否决所有有界native条件扰动，也没有证明任何sigma或方向合适。实际E9的有限响应、误差曲率、branch、原九项分项、训练动态以及完整rollout质量仍UNKNOWN。单点loss下降、低jerk或较低条件敏感度都不能替代姿态、幅度、表情、自然度、协调及全部成本。

本轮仅本机源/AST/hash/文档协调和手工数学，无研究载荷、模型、AD、数值模拟、远端、训练或新活动预算。假设将来做扰动训练，额外G/joint前向、全部九项、随机状态、存储/IO与可能噪声级输入都要计成本；没有实测NFE/RSS/时间节省。[质量/成本判决](../../logs/c010_native_condition_objective_curvature_JSON_20261109_v1/quality_cost_verdict.json)。

I/AT各755更新、v5回退1115/1039/1268、六比较17340成本/30核心/all REGRESSION_STOP与H_P_DEFICIT_ONLY=false保持。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN、IO11/observer UNKNOWN、旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED，v79实际退出/配额未知及所有旧数据/权重/SHA/STOP/claim/null/未知计数保留；308条前序绑定复核，默认推理和用户代码不改、无Git提交推送或其它服务器操作。

唯一下一为**ONE_NATIVE_E_CONDITION_EVEN_RESPONSE_COMPLETE_DESIGN**：设计一个当前train桥上对native自由E条件作有界正负配对干预的完整有限case问题，检验原总loss的偶响应是否出现可分辨负值，并保留九项及G值变化。两尺度只能为数值/支撑识别给来源理由，不能从本手工反例拟合训练sigma；不冒充Hessian、总体因果份额或动作质量。先排重旧receiver/交换/VJP、v73 Mel增益和v79残差跨time问题，冻结全部样本/对照/调用与IO成本、身份/资源/运输/退出门，给一次完整admit/reject判决；未闭合则转独立有价值分析，不拆准备队列。该下一项只准设计，当前没有grant/实现/远端/新预算，不复用旧余额或重跑v79。[唯一下一](../../logs/c010_native_condition_objective_curvature_JSON_20261109_v1/next_single_unit.json)。
