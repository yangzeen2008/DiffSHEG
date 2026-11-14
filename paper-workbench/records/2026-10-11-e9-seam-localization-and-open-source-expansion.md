# E9续写接缝定位与六片开放开发输入准备

记录：R-2026-10-11-012；实验：E-170；决策：D-123。承接[完整25/50步实测R011](2026-10-11-e9-quality-first-closed-loop-comparison.md)。**本轮在CPU完成接缝定位：占25.424%的jerk计算位置集中了约40.7%的生成手臂jerk能量，GT为16.603%；段内仍约2.06倍GT。另已生成6片、4位说话人的完整条件包，并独立逐字节核对。** 这两项分别提供连续动画问题的位置证据和扩大采样步数比较的可复用输入；六片的新25步质量与GPU成本尚未执行。

## 实际完成及验证

固定读取已封印E169输出：Scott `2_scott_0_26_26`、Lawrence `4_lawrence_0_108_108`，seed144123/244123，RK4/50和25，全部自身历史180提交帧。新协议绑定18输入及88份源码，先核对原执行就绪协议、完整输出封印、父完成/清理、质量发布与独立审计关联，再读数组。E9检查点仅流式核对身份，没有加载网络。

每条链的续写边界为提交帧30、40、……、170。每个边界b使用起点b−3、b−2、b−1的三个四帧jerk模板；177个模板精确拆成45个接缝、132个内部模板，无跨片/种子/条件差分。姿态jerk为局部SO(3)主旋转增量速度的二阶差分分量RMS代理，不称为协变jerk；表情为原始系数三阶差分。边界及重叠窗都不是独立源样本。

实际保存120个边界案例、8条链、4个按源片汇总、60个配对边界变化、4个配对链变化及24份完整排序。全部姿态/手臂/手指/左右手指与全脸/上脸/嘴颌/jawOpen/眉毛组均保留，包含相邻帧位移、jerk、GT、匹配误差和能量分解。排序预先固定为手臂、手指、嘴颌的边界jerk最大值，不筛掉其它边界。

| 验证 | 实际结果 |
|---|---|
| 生产CPU检查 | 25/25通过，原日志与源SHA冻结；默认仅验证、不评分 |
| 独立数学负控 | 6/6通过，覆盖模板支持、单位、零匹配误差、跨链隔离和平方能量汇总 |
| 一次CPU分析 | 共享入口4.812秒，RSS峰值92,356,608 B，报告2,247,048 B；60秒/1GiB/16MiB合作式预算内，不声称OS硬限制 |
| 独立实际复算 | 62,924个数值、全部支持/排序和360个分解残差通过；最大绝对差0.00390625出现在大平方能量尺度，最大相对差1.354e−11；原先冻结rel1e−10/abs1e−9不变 |
| 数据包检查 | 13/13通过，CPU组包2.578秒、外层5.844秒，5个成员实际26,842,253 B＜32MiB |
| 独立组包审计 | 37项当前输入绑定，9,546,528个数组元素与原bank/archive逐字节一致；坐标解码复核脸最大差4.196e−8、旋转最大差3.487e−6度 |

独立接缝审计v1完成输入封印检查后读取已完成的输出/bank/archive数组，在将原始aa_std直接与bank有效统计比较时拒绝。保留v1源码、日志和负回执；v2按既有`max(float32(aa_std),0.01)`契约修正审计，生产源码/协议/输出及比较容差未改。归一化有效统计与原始统计不能混用。成功终态另存v2。

本轮没有模型/GPU调用或优化器更新，没有读取sealed/reserved输出。原3034项冻结历史、E169报告与正式正文SHA保持；新发布的pending硬链接与完成封印同留，不能因pending文件存在就判为失败。

## 接缝集中与段内问题同时存在

下表每步数先在四条完整链内算导数，再汇总平方能量，不平均四个RMS。GT因配对种子重复出现，保持相同权重，不增加独立GT源数。接缝能量份额为接缝平方和/全部平方和；模板份额45/177＝25.424%仅是位置参考，真实运动没有均匀能量假设。

| 区域 | GT接缝能量份额 | 50步接缝能量份额 | 25步接缝能量份额 | 50/25接缝jerk RMS相对GT | 50/25段内jerk RMS相对GT |
|---|---:|---:|---:|---:|---:|
| 手臂 | 16.603% | 40.716% | 40.693% | 3.8317 / 3.8437 | 2.0630 / 2.0704 |
| 手指 | 29.728% | 37.898% | 37.511% | 2.1523 / 2.1688 | 1.7920 / 1.8207 |
| 嘴/颌 | 30.135% | 36.287% | 36.321% | 1.0687 / 1.0696 | 0.9300 / 0.9302 |

手臂的接缝集中现象在50和25步都存在，减步没有消除它；同时生成手臂约59.3%的jerk能量仍在段内，不能把问题完全归因于窗口交接。手指25步接缝份额略低，但接缝和内部的绝对jerk均增加；能量份额下降不能独立解释成质量改善。嘴/颌段内jerk低于GT也不能代表自然度或保真，这要与R011的姿态、幅度、表达误差及种子响应共同看。

逐链最大手臂边界位置已定位：seed144123下Scott两步数均在帧50、Lawrence均在帧40；seed244123下Scott由50步帧30变为25步帧40，Lawrence均在帧160。最大值并不都在首个续写边界，不能只用首窗验证连续生成。全部15个边界及其GT仍在原报告和热图中，不把这些后验位置当预定修复靶点或因果证明。

这项结果直接对应论文的连续语音驱动多模态动画质量：采样成本降低后，哪些时间位置、身体区域仍有异常动态。当前证据是两条开放train片的描述性定位，尚不识别模型内机制，不证明抖动视觉感受、自然度、泛化或非劣。

## 六片完整条件包与原批量布局

选择规则是E148全部四条加E149全部两条已开放train片，先定源清单，没有按质量挑片。每片16连续34帧窗，180提交帧/12秒，两种子；条件含原始audio、Mel、HuBERT、speaker、归一化目标、184帧含末端前视的拼接GT与141旋转+51表情原始GT。当前principal统计、47关节/51表情名字、源文件SHA及窗/历史连续性已核对。

| 全局序号 | 源片 | speaker | 历史布局 |
|---|---|---:|---|
| 0 | `1_wayne_0_22_22` | 0 | E148 batch4位置0 |
| 1 | `2_scott_0_101_101` | 1 | E148 batch4位置1 |
| 2 | `3_solomon_0_57_57` | 2 | E148 batch4位置2 |
| 3 | `4_lawrence_0_6_6` | 3 | E148 batch4位置3 |
| 4 | `2_scott_0_26_26` | 1 | E149 batch2位置0 |
| 5 | `4_lawrence_0_108_108` | 3 | E149 batch2位置1 |

E148没有历史completion.json，保留该事实；其protocol/fm_report/verification与实际NPZ已绑定。seed144123来自E144四条已开放characterize train片的全链归档，seed244123由E148新增生成。补充CPU来源审计核对原batch4、仅四条实际sampled_clips及输入/统计/旧seed全链逐字节相同，不读取reserved数组，不构造缺失历史完成封印。

完整六片包只是输入准备，不能把E169的batch2重放门套到batch4。拆batch4成两个batch2会改变执行布局；未来两组分别保留原4+2布局、各自历史、两个种子、完整50归档逐字节门先于任何25。每组一次对照解析调用为9900（正式9600＋暖场300），两组总19800；批宽4的200NFE仍是200次批量模型调用，计算量和墙钟并不等于batch2。

已另存数据卡、两组设计卡与完整CPU发布封印。新batch4冷首窗成本、现场资源/退出门、新完整50重放及六片25步质量全部PENDING，当前没有新GPU入口。每GPU作业仍拟用900秒/10000调用/2GiB CUDA allocated/8GiB所属RSS/32MiB实际导出上限；本轮26.84MB输入组包的32MiB上限是独立CPU发布范围，不与未来runtime产物混为一项预算。

备用盘点还确认：E114的12条已开放train候选全部192个既有HuBERT文件存在且header/窗索引匹配；E100另有四片20窗完整audio/Mel/HuBERT条件。但这些旧E14材料没有可直接替代的新E9完整参考，本轮未从LMDB扩取或假装已完成更大对照。

## 重复计时可行性及D-123

E169 batch2正式50＋25采样364.681秒，暖场11.484秒，其余父工作18.741秒。三重复同进程29100NFE估算总1124.268秒，采样本身1094.043秒已超900；旧三重复协议与失败保持，不能以此容量估算宣称实测重复性。若未来分三个独立9900作业，每次重算300暖场，累计29700NFE、按旧成本估算1184.718秒，各进程仍独立受限。20%敏感性余量不是置信区间。

batch2容量估算不能用于batch4。计时重复仍受先50后25的顺序影响，分次运行可观察该顺序下重复性，不能消除顺序偏差；反向顺序需另设计并计入先行重放成本。六片也仍是开放train开发源，两个种子、重叠窗口、重复计时属于同源嵌套观测，speaker聚类关系保留，不能变成独立大量样本。

D-123：将接缝和段内联合统计纳入后续全部完整链复核；保留25为开发候选。下一项先实现并CPU验证原batch4冷首窗200NFE成本入口与停止/身份门，再按实际成本决定原预算内的六片分组对照。完整50新门必须保留，不从本轮定位选训练lambda、不使用平滑掩盖问题、不自动长训或晋升默认。正式非劣、计时稳定性、主比较、自然度、真实音频端到端效率继续开放；VJP科学FAIL/完整0/2和训练NO-GO保持。

## 证据与图

- [新CPU协议](../../bvh_output/official_diffsheg/e9_solver_seam_diagnostics_cpu_v1/protocol.json)、[120边界完整报告](../../bvh_output/official_diffsheg/e9_solver_seam_diagnostics_cpu_v1/seam_diagnostics.json)、[发布封印](../../bvh_output/official_diffsheg/e9_solver_seam_diagnostics_cpu_v1/seam_diagnostics_completion.json)、[一次CPU入口](../../logs/e170_solver_expansion_preparation_20261011/seam_analysis_entry_receipt_v1.json)。
- [25项检查与源码](../../logs/e170_solver_expansion_preparation_20261011/seam_cpu_checks_v1.json)、[独立6项数学检查](../../logs/e170_solver_expansion_preparation_20261011/independent_seam_cpu_checks_receipt_v1.json)、[v1审计拒绝](../../logs/e170_solver_expansion_preparation_20261011/independent_seam_review_rejection_v1.json)、[v2独立实际复算](../../logs/e170_solver_expansion_preparation_20261011/independent_seam_review_terminal_v2.json)。
- [六片数据卡](../../logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_bank_v1/data_card_v1.json)、[原4+2布局作业卡](../../logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_bank_v1/job_cards_v1.json)、[CPU组包完成](../../logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_bank_v1/completion.json)、[13项组包检查](../../logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_checks_receipt_v1.json)、[独立逐字节审计](../../logs/e170_solver_expansion_preparation_20261011/root_expanded6_audit_receipt_v1.json)、[E148旧种子来源补充](../../logs/e170_solver_expansion_preparation_20261011/e148_first_seed_provenance_receipt_v1.json)。
- [备用开放源盘点](../../logs/e170_solver_expansion_preparation_20261011/open_train_inventory_receipt_v1.json)、[batch2重复成本设计](../../logs/e170_solver_expansion_preparation_20261011/repeat_design_v1.json)、[batch4布局补充](../../logs/e170_solver_expansion_preparation_20261011/repeat_design_batch4_amendment_v1.json)。
- [接缝能量图PNG](../../logs/e170_solver_expansion_preparation_20261011/plots_seam_v1/seam_energy_share_v1.png) / [SVG](../../logs/e170_solver_expansion_preparation_20261011/plots_seam_v1/seam_energy_share_v1.svg)、[8链逐边界热图PNG](../../logs/e170_solver_expansion_preparation_20261011/plots_seam_v1/arm_boundary_ratio_heatmap_v1.png) / [SVG](../../logs/e170_solver_expansion_preparation_20261011/plots_seam_v1/arm_boundary_ratio_heatmap_v1.svg)、[描述摘要](../../logs/e170_solver_expansion_preparation_20261011/plots_seam_v1/descriptive_summary_v1.json)、[图面核验](../../logs/e170_solver_expansion_preparation_20261011/plots_seam_v1/plot_visual_review_v1.json)。
