# C-010 结果与讨论 v90：两项原始field预条件方法筛查

2026-11-09。承接[v89](2026-11-09-c010-results-discussion-draft-v89.md)，先排重后筛查恰两项原方法：PFM arXiv2603.02337v4（2026-11-06，45页）与Boundary RF arXiv2506.15864v2（2025-10-19，14页）。只用原文/作者页面/官方固定仓库；12个相关整页已视觉核验，无模型/数组/AD/模拟/远端/新预算。

## 结论与减少的不确定性

**两项方法都不准直接移植。PFM改变目标空间、训练路径与逆映射成本，不能称原192维九项目标未变；Boundary RF改变边界参数化，必须先转换时间/符号和条件law，且原生图像指标并非全优。** 原生正结果保留，但低路径条件数不保证低解码误差，参数匹配不等于全部训练成本匹配。

官方实现也未闭合：PFM固定树只有项目网页/素材脚本/README/许可，根README明确代码待发布；Boundary论文/作者条目未取得专属代码，所链FLUX仅用于图例。没有用第三方复现或通用RF包补成实现证据。缺码不是本轮停止研究的理由：已完成公式、原生负结果、成本和当前迁移边界审查，唯一下一转native条件边界law。

## 1. 原始来源与固定身份

PFM当前标题为Preconditioned Flow Matching；v1标题Preconditioned Score and Flow Matching，不混用旧版实验。实际[PFM v4 PDF](../../logs/c010_flow_field_preconditioning_primary_JSON_20261109_v1/pfm_2603.02337v4.pdf)为23688125字节、SHA256 `1e330d6ebd2ca53f21c967a49cf3927c9f35e325c8d1442e1d7ad2f051e26c7e`；[Boundary v2 PDF](../../logs/c010_flow_field_preconditioning_primary_JSON_20261109_v1/boundary_rf_2506.15864v2.pdf)为12813677字节、SHA256 `3c303db371f192730a153b688a1c17f4d45ead013f048e5bde41499f7e7f1275`。版本来自实际PDF页首与[arXiv PFM](https://arxiv.org/abs/2603.02337v4)、[arXiv Boundary](https://arxiv.org/abs/2506.15864v2)。

PFM官方提交固定为`e186ea8c46f4524176a7e13094c9d408eb16678a`，递归tree未截断；4份文本的实际SHA256及Git blob SHA1与tree逐字节一致。[固定根README](https://github.com/ahxmeds/preconditioned-flow-matching/blob/e186ea8c46f4524176a7e13094c9d408eb16678a/README.md)的“Code will be released soon”与实际树相符；网页README里泛称released implementation不能补齐不存在的训练文件。网页素材builder不当论文训练实现，也没有执行。[作者Boundary论文条目](https://hxixixh.github.io/)没有专属Code链接；这只描述已检查来源，不宣称任何地方都不存在代码。

视觉页：PFM7/9/10/35/36/37/44；Boundary3/4/6/7/11，见[visual_verification](../../logs/c010_flow_field_preconditioning_primary_JSON_20261109_v1/visual_verification.json)。CVF403与web大PDF长度失败后改取版本化arXiv，未反复请求失败CVF；首次页图读取suffix错误和GBK控制台文本错误均保留，原文件未覆盖。字体提取警告不以纯text冒充视觉核验。

## 2. PFM：目标变换并不是保持原桥的普通输入缩放

原文p7 Algorithm1先学习P，把目标B变成P(B)，用新Gaussian参考训练main flow，再经P⁻¹解码；p7定理的线性白化假设H正定。p44的实际MNIST训练采用sin/cos插值、64维VAE latent，不能把理论linear示例或原FM形式当作当前34帧/192维线性桥。详见[原方法](https://arxiv.org/html/2603.02337v4#S4)。

本项目推断：即使P(B)=MB，fresh Gaussian到MB的路径拉回后为(1−τ)M⁻¹Z+τB，其起点协方差M⁻¹M⁻ᵀ一般不是原I；若改为整体坐标变换原桥，Euclidean速度误差又变成eᵀMᵀMe，除非另行恢复原度量。非线性P⁻¹的直线路径一般也不是原直线，物理姿态/Huber/时间损失必须解码后重算，G/E分块与known mask可能被混合。因此“标准下游FM形式”不等于“原九项和原桥未改”。这是当前迁移审查，不是在重开旧std²/Adam度量路线。

同时，v89人工退化H没有通常H⁻¹/²，线性可逆变换保持秩；不能用该正定定理声称解决端点gap。**不声称非线性变换保持全局协方差秩。** 解码小误差满足δB=J_(P⁻¹)δz+O(||δz||²)，需控制inverse operator norm，不能只看路径条件数或Jacobian条件数。

原PDF Table1中MNIST baseline FID5.97，NF/FМ预条件分别2.74/3.98；NF的FID/MMD较低，而FM的precision/recall较高，未呈全指标支配。Table2还保留AFHQ recall .5396→.5297、CIFAR precision .8097→.7856的回退。Table6三seed双模态例更直接：不预条件MMD(×10⁻³)=114.69±4.26，部分γ=.5为55.74±17.32，完全γ=1却324.64±5.02；对应path condition849.75→1.21、inverse norm1→22.66。**更好条件数不等于更好解码质量**，不作显著性或E9因果份额推断。[原文表与逆映射分析](https://arxiv.org/html/2603.02337v4#A7.SS9)。

完整成本不能省：Table1的compute-matched是增加baseline参数至3.37M来匹配2.32M main＋1.05M preconditioner。Table4 main均60NFE，NF另有一次direct inverse不计ODE NFE，FM逆流再60，总120。p36明确额外训练阶段未按wall time/FLOPs归一。Table9甚至main FM-preconditioned LR1e−3/batch1024，对比base/NF2e−4/batch4096；另有NF450/FM650 max epochs。不能将此原生结果单独归因几何，更不能套作当前预算。[原文成本对照](https://arxiv.org/html/2603.02337v4#A7.SS7)。

## 3. Boundary RF：边界代数、时间方向和调用成本

原文用τ=0 noise、τ=1 data，与当前t方向相反；linear case须τ=1−t、f_current=−v_paper。原文独立endpoint设定给v_paper(x,0)=μ−x、v_paper(x,1)=x，μ为data均值。mask为g(τ)(μ−x)+f(τ)x+h(τ)m_θ；默认cos(πτ/2)、sin(πτ/2)、sin(πτ)。减法为x+m_θ(x,τ)−m_θ(x,1)，一次场需两次network前向。p11 AppendixA1采用logit-normal时间采样，Eq9保留η_τ场MSE；没有固定实现，不能认证η/状态策略或说等于原uniform-unit目标。[原文参数化](https://arxiv.org/html/2506.15864v2#S3)。

当前clean t=0的数据端条件因此对应**f_current=−x**，不是+x；noise t=1对应x−μ。当前G具有audio/person/provided U/native E条件，μ的条件版本与自由/已知field可识别性尚未认证。不能直接用原文无条件全局μ，不把known未监督field当作已确定的最优边界。原文边界点代数也不自动证明所有收缩支撑的连续极限，v89边界例仍适用。

原文Table1 ImageNet Euler FID6.87→mask6.63/subtraction6.32，但mask IS130.08→122.35，subtraction precision .67→.66；SDE FID6.79→6.18/6.38，CFG-SDE mask recall .50→.49。保留收益/回退，不拿FID替代自然度或协调。mask一场一network，subtraction约两倍，m(x,1)随每个stage的x改变，不能只在整条rollout开头算一次。消融支持某些单边界收益，却不认证当前joint动作或原九项。[原生实验与消融](https://arxiv.org/html/2506.15864v2#S5)。

当前冻结配置50步RK4、每窗200个joint场调用，原文Euler/SDE和score误差论证不是同一采样程序。若只在G双算且正确夹持/缓存E/shared，最低也额外G/private-HuBERT；若包装整joint则E/shared也翻倍，缓存等价从未认证。dropout/BN/AMP/flags不一致还可能破坏同函数相减的数值取消；没有官方代码不能补齐这些门。原checkpoint即刻套wrapper会改变函数，不是已获授权的默认推理修复。

## 4. 原九项、全部质量与准入

| 路线 | 可保留证据 | 当前阻碍/代价 |
|---|---|---|
| PFM | 原生目标几何与图像收益、逆映射误差分析 | 新P训练/变换数据/新桥/逆解码，存在完整白化负例；非原九项同实验；官方训练实现待发布 |
| Boundary mask | 一次场调用的代数约束及部分图像收益 | 当前方向/条件均值/known-free约束未闭合，原文logit-normal/η及九项迁移不等价 |
| Boundary subtraction | 单数据端边界与部分更优FID/IS | 两次前向、状态取消与分支缓存未知，无当前checkpoint/动作证据 |
| 全部动作质量 | 无新增测量 | pose/amplitude/expression NOT_MEASURED，naturalness NOT_MEASURED，coordination NOT_ESTABLISHED |

原FM1000、G vel1000/tail250/acc500/jerk100、E vel1000/acc500/jerk100、semantic Huber100及192分母/mask/sem保持，未写任何候选实现。未来还须参数/optimizer、辅助训练/样本、E/G/shared/private-audio与全部view、BN/EMA/RNG/flags、memory/FLOPs/IO/latency、准备和双向运输、全部质量代价；没有从论文GPU资源/参数数目推导本任务预算。

I/AT各755更新、v5回退1115/1039/1268、六比较17340代价/30核心/全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原neural最终RNG/flags、IO11/observer UNKNOWN，旧32MiB/180s NOT_CERTIFIED/helper identity NOT_RECORDED；v79实际Python/helper退出与quota UNKNOWN；v83准备超限及static helper身份/RSS/IO未知保持。426条前继绑定含重复逐字节核验，所有旧SHA/STOP/claim/null/未知计数与用户改动不变。

研究计算/实验准备/LAN传输均0秒，模型/数组/权重/forward/AD/更新/远端0；本机文献/源码HTTP、渲染和分析非零。下载段8.1736149秒、固定文本段3.6504042秒分别记录，不含此前web/connector及失败段，**不声称整轮来源采集全计时**，也不计入旧实验准备预算。

判决：**TWO_PRIMARY_METHODS_SCREENED_DIRECT_TRANSPLANT_NO_GO**。没有实现/训练/新预算/默认改动；v79/v83不补plan/修改/执行/重试/v2/regrant，不永久禁训。

## 唯一下一步

**ONE_CONDITIONAL_NATIVE_FM_BOUNDARY_LAW_REVIEW**：仅冻结源/手工条件law审查，确定native E、audio/person/提供U下自由G是否仍有可用hard endpoint identity；区分真正端点和收缩支撑极限，明确条件独立性、conditional mean和known未监督field，给正条件及无条件均值误移植的合法反例，完整X_G/原九项/全部质量成本保留。不重开PFM/NF训练、旧std²/Adam路线，不重复下载/代码可用性轮询或接口准备，无载荷/模型/AD/模拟/远端/实现/训练/预算。

证据：[final_state](../../logs/c010_flow_field_preconditioning_primary_JSON_20261109_v1/final_state.json)、[results](../../logs/c010_flow_field_preconditioning_primary_JSON_20261109_v1/primary_method_results.json)、[transfer_audit](../../logs/c010_flow_field_preconditioning_primary_JSON_20261109_v1/objective_and_transfer_audit.json)、[source_index](../../logs/c010_flow_field_preconditioning_primary_JSON_20261109_v1/fixed_source_index.json)、[limitations](../../logs/c010_flow_field_preconditioning_primary_JSON_20261109_v1/acquisition_limitations.json)、[next](../../logs/c010_flow_field_preconditioning_primary_JSON_20261109_v1/next_single_unit.json)。
