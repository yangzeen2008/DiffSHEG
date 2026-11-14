# C-010 结果与讨论 v108：梯度复用未准入，clip标量交换还须满足可达条件

2026-11-09。完成 ONE_EXISTING_OPEN_GRADIENT_MODAL_CLIP_COUNTERFACTUAL_UNIT 的元数据可行性判决，随后完成独立的clip干预可达性手工审查，接续[v107](2026-11-09-c010-results-discussion-draft-v107.md)。[证据入口](../../logs/c010_existing_gradient_modal_clip_reuse_JSON_20261109_v1/final_state.json)、[固定探测合同](../../logs/c010_existing_gradient_modal_clip_reuse_JSON_20261109_v1/metadata_contract.json)、[实际回执](../../logs/c010_existing_gradient_modal_clip_reuse_JSON_20261109_v1/metadata_preflight_result.json)、[可达性关系](../../logs/c010_existing_gradient_modal_clip_reuse_JSON_20261109_v1/clip_intervention_reachability.json)。没有研究计算、载荷读取、模型、VJP、更新或动作评价。

## 判决与减少的不确定性

**本次直接复用不准入：本机八梯度及清单存在，但授权192.168.50.158的同一声明路径上，八个梯度文件和九份布局/分支元数据均不存在。** 固定主机/SSH身份及元数据入口已核验。远端父checkpoint只有同名文件/1878148394字节的存在见证，本轮未打开或hash其内容，不能称父Adam身份已认证。

这里不是数据丢失结论，也不是VJP/训练失败。确切减少的是“现有本机产物是否已在授权计算主机的声明位置可直接读回”的未知；答案是否。没有搜索其它服务器或封存命名空间，也没有根据本机文件存在推测远端可用。旧八次VJP及其结果仍保留。

按[v107当前单元](2026-11-09-c010-results-discussion-draft-v107.md)的退出条件，缺少精确远端输入绑定后收束，不启动研究owner/worker、不复活旧claim/activation、不签发研究grant、不搬运约5GB梯度或据旧余额扩大数据输入。新大载荷运输、远端完整源/总账、父moments内容认证及资源合同并未完成；不能把元数据探测当这些门已经通过。**这次单元不留准备/重试版本队列。** 解除需精确的合法开放LAN路径及完整内容绑定，或另有完整输入转移/资源合同；旧8/8观察入口、AT训练及原STOP不会自动恢复。

## 已有源与本次真实探测

原v2 writer声明 `observation/gradients/layout.json`、8个`*.fp32.bin`与8份分支JSON；源码只作阅读，未执行旧worker。原layout有552参数行，private G按`encoder_ges.`前缀有262行；这是参数归属元数据，不是物理关节分工。旧readback对九份布局/分支JSON的SHA保存齐全，本轮逐字节匹配。八个本机文件长度均624168896字节，分支元数据声明合计4993351168字节；**本轮只stat长度，未打开这些bin或重新核验其内容SHA**。

父Adam在原worker中由已绑定checkpoint的`opt_encoder`状态提供，不是八梯度目录里的独立moment文件。若未来复用，必须验证父checkpoint/参数布局与moment ID对应、step1510和原lr/betas/eps，不能把历史`actual_parent_authentication`当新主机上的内容认证。本轮只引用原元数据，不加载Torch/checkpoint。

连接前核验既有固定连接器、传递源和pin模块SHA，沿用ED25519 `SHA256:U3foVZA/I/RNhdkDI5Ki65naleftykBetPMzZb6YjgQ`与RejectPolicy，只连接192.168.50.158。实际远端返回WIN-V3J7UIJ7742/Administrator，PowerShell PID290696、创建FILETIME134387089405824155，原生退出0；身份stdout153字节。stderr596字节为GB18030编码CLIXML progress，两条“正在准备首次使用模块”完成消息，未发现Error记录；原字节保留。UTF-8直接读该stderr曾报UnicodeDecodeError，随后按GB18030解释，不改原回执。

本次探测合同先落盘，限制一个精确元数据入口、最长60秒总连接/探测、35秒远端命令、512MiB本机RSS、1MiB原始流、短命令≤1500字符，均不大于所引用原限额；这些是元数据子cap，**不是新的研究预算**。实际准备2.2960000000020955秒，其中固定连接0.125秒，本机峰RSS40235008字节；远端入口自报峰RSS85168128字节。输出原始stderr和stdout、每个SFTP lstat及缺失状态保留。未创建远端工作根/研究进程或登记研究claim，无研究恢复对象；SSH通道原生退出和连接关闭不补认证旧neural或旧helper身份。

科学载荷传输/研究计算各0秒，SSH控制流非零；不能把payload=0写成网络总流量为0。完整GPU空闲、family32GiB/input40GiB、父内容SHA及研究资源/恢复退出门因本次未准入而未执行，不把未知填PASS。对输入缺失不做第二次相同探测，不修补旧v79/v83元数据入口。

## 独立分析：交换clip系数未必是可实现的非G范数干预

元数据单元关闭后，仍可在不读数组的条件下解决一个实际设计歧义。v107证明固定g_G、改变共同系数c可改变Adam公式；它给出的两系数均来自合法非G范数。本轮审查更窄命题：**从另一个完整梯度借来的clip系数，是否总能只改变非G范数、保持当前g_G来实现？答案否。**

令s=||g_G||、r=||g_other||，C=.5、δ=10^−6，共同系数仍为

`c(r)=min(1,C/(sqrt(s²+r²)+δ))`。

在任意r≥0、other块至少有一个坐标的算法参考中，最大系数是

`c_max(s)=min(1,C/(s+δ))`，

可达正系数为`0<c≤c_max(s)`。若还限定非G原始向量的方向/每坐标上限，则可达集只会缩小；这里给系数交换尽可能宽松的条件，不声称任意r可由真实网络/数据产生。

对目标`0<c<1`，精确反解为

`N*=C/c−δ`，`r*=sqrt((N*)²−s²)`，

其存在的充要条件为`N*≥s`。`c=1`则要求`s≤C−δ`，且可取`r≤sqrt((C−δ)²−s²)`。不能只看根号内平方非负：N*必须是非负总范数，故明确保留N*≥s。δ保留，不把实现阈值当恰为N≤C。

**有限反例。** 固定当前G范数s_A=1；另一个梯度取G范数s_B=1/2、非G范数`sqrt((1−δ)²−1/4)`，后者合法，总范数1−δ，所以其c_B=1/2。把c_B直接施于A时，要求A总范数也为1−δ<1=s_A，不可能只改A的非G块做到。它是合法的“改clip算子”数值操作，却不是声明的“只改非G范数”中介干预。对A选择c=1/10则有N*=5−δ≥1、可实现的r*，给出非空的正控制。全为手工代数，未运行数值例。

因此，两个实际梯度A/B的系数交叉应用前，必须检查`N_A≥s_B`与`N_B≥s_A`，分别认证两条交叉边。现有六个全局c值没有给六个private G范数，不能仅凭这份摘要认证全部交叉控制。没有把这些条件代入当前梯度、计算新比例或宣称某一实际边已不可达。

## 即使可达，也不能唯一分摊I/AT终点或动作份额

记D(g,c)为固定G旧moments/超参下的完整G公式位移。两个完整梯度的四角记`D_AA=D(g_A,c_A)`、`D_AB=D(g_A,c_B)`、`D_BA=D(g_B,c_A)`、`D_BB=D(g_B,c_B)`。若交叉边通过上面的可达门，则

`D_AA−D_BB=(D_AA−D_AB)+(D_AB−D_BB)`，

也等于

`(D_AA−D_BA)+(D_BA−D_BB)`。

两种分解的“系数贡献”之差为交互`I=D_AA−D_AB−D_BA+D_BB`。若I非零，固定另一条边就会改变分量，不能无声明分成唯一“G梯度份额/非G裁剪份额”。即便I恰为零，也只完成这一次固定state的向量分解，不证明755步训练/Adam状态因果、实际输入改变的可实现性、物理方向或自然度。向量差的范数也不线性相加，不能拿差范数比直接宣布因果百分比。

更不能从改变非G raw梯度范数，推断改变E条件本身：other含shared梯度；改E参数/输入/loss常会同时改变g_G和shared路径。该后处理算法干预应以其实际对象命名，不能偷换成“修复表情就改善G”。本轮把可达性与分解定义补齐后就结束这一手工分析，不继续一般Adam toy或新优化器扫描。

## 基线、收益/退化与唯一下一

本轮收益是明确复用资格的实际缺口，并排除一个会污染下一受控设计的系数交换捷径。没有新G位移读数或动作改善/退化。I/AT各755、v5退化1115/1039/1268、六比较17340 costs/30core、全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持；九项权重、192分母/mask/known U、原推理与全部已测pose/幅度/表情/world-hand值不改。naturalness未测、coordination未建立、原neural最后RNG/flags、IO11/observer、旧资源/退出/身份与v79/v83所有未知计数保持，不因新元数据0退出回填。

1084条继承绑定（1044+40）和本轮源/合法元数据核验；无本机研究计算/载荷哈希/权重/数组/模型/AD/优化器/更新/远端科学角色，未读封存输出、未改用户代码或默认推理、未提交/推送Git。三次同阻塞规则不要求重复一个已经明确缺输入的入口；该次缺失单元直接收束。旧3小时及所有剩余时间不转新预算。

**唯一下一 ONE_MATCH_TTSG_FIXED_COUPLING_CODE_IDENTITY_SCREEN**：转到一项独立且具体的原始代码问题，核验Match-TTSG的OT-CFM到底是逐目标条件Gaussian路径，还是具有显式批内重配的耦合；其固定官方训练源码相对当前独立Gaussian桥，究竟新增了什么条件/联合端点对象与成本。旧[方法/实验阅读](2026-10-21-c010-primary-method-and-coordination-gap.md)及[10月24日跨条件重配反例](2026-10-24-c010-conditional-pairing-design-check.md)都保留，不重读实验指标来冒充新核验，不把“OT-CFM”标签当显式批内OT证据，不重开已否决的跨语音噪声重配。

本轮只核对作者[arXiv身份页2310.05181v2](https://arxiv.org/abs/2310.05181v2)：标题为《Unified speech and gesture synthesis using flow matching》，Mehta等，2024-01-09版本；未在本轮读全文或下载PDF。下一单元至多核验该固定原文必要方法定义与官方仓库相关四文件，必须与旧已读范围排重，给出实质差异或“该标签未提供新机制”的明确判决、原生收益/退化及完整质量/资源边界；不实现、不读数据/旧输出、不运行模型/数组/AD/远端/训练或发新预算。当前active_run=false、preparation_queue=false、new_budget=false，无梯度搬运/准备重试队列。
