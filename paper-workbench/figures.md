# 图表台账

> **当前图2026-10-14 E290**：四实际阶段的pose/自身jerk/手指与表情活动图已生成并检查；baseline/full8明确标为历史参照，近似柱高不证明数值恒等或统计等价。见[结果](records/2026-10-14-reconstruction-rollout-ablation-result.md)。

> **当前开发图2026-10-14**：E288三阶段自身jerk和手指/表情活动图已由E287原始轨迹生成并视觉核验；PNG/PDF同画布导出，PDF未额外渲染。本轮无新模型生成或更新。见[动态分解与论文转写](records/2026-10-14-rollout-learning-tradeoff-and-paper-transfer.md)。

> E229新50/12/17 CPU控制全PASS与四reader元数据保存完成；尚无新GPU成本、梯度或模型质量图表。见[R072](records/2026-10-12-native-executor-admission.md)。


> E228首轮50=43ok/1FAIL/6ERROR、IO12/组件17 PASS；独立修复7 PASS不补成原50或79 PASS。没有新GPU成本或模型图表。见[R071](records/2026-10-12-native-executor-integration.md)。


> E227保存bridge14/Job12/STOP13独立CPU控制；fake CloseHandle返回和脚本QPC不是物理释放、Native/GPU成本或新预算。见[R070](records/2026-10-12-native-execution-bridge.md)。


> E226真实runtime8/stdlib源/NVML文件raw与16材料stat；50+12 CPU控制保原件，CPU耗时不是Native/GPU成本，NVML文件hash不是设备查询。见[R069](records/2026-10-12-native-protocol-producer.md)。

> E225保存32项CPU读取器控制；cold fake callbacks/脚本耗时不是Native/GPU成本，typed declarations不是fresh input proof。见[R068](records/2026-10-12-native-reader-adapters.md)。

> E224保存50项current-source CPU事实；脚本ticks与harness耗时不是native/GPU成本，active inventory不是完整live graph。见[R067](records/2026-10-12-current-native-protocol.md)。

> E223保存28项合成CPU事实与故障prefix；CPU/脚本interval不是native/GPU成本，import inventory不是完整live call graph。见[R066](records/2026-10-12-native-recovery.md)。

> E222保存50项具名CPU事实、66项静态import源与8个阻塞；不绘为完整native/GPU成本或质量收益。见[R065](records/2026-10-12-native-admission-plan.md)。

> E221只保存19stage源码计划和脚本timing/trace；父子inclusive不相加、last64非全API ledger，不绘为native/GPU成本或质量收益。见[R064](records/2026-10-12-full-guard-wiring-r2.md)。

> E221只保存19stage源码计划和脚本timing/trace；父子inclusive不相加、last64非全API ledger，不绘为native/GPU成本或质量收益。见[R063](records/2026-10-12-full-guard-wiring.md)。

> E220只保存一个mixed cleanup span和外层协作区间，不相加、不绘为完整guard或GPU加速；真实EMPTY Job与script clock/ledger/debug标记分开。见[R062](records/2026-10-12-native-cleanup-component.md)。

> E219保存22处源码锚点、19计时分项计划与8case逻辑顺序；不绘为真实native耗时，父子span不相加、不按callback投影。见[R061](records/2026-10-12-full-guard-protocol.md)。

> E218原样保存各scope/variant全部elapsed和32个完整ABBA块；identity_control不作噪声扣减，不trim较慢值，不相加组合/分项，不绘为GPU或完整guard速度比。见[R060](records/2026-10-12-serial-export-pair.md)。

> E217按同block ABBA完整四项均值派生CPU对照，全部variant样本及较慢结果保留；线程改变跨file顺序，组合含分项，不相加、不绘成GPU/完整guard速度比。见[R059](records/2026-10-12-metadata-thread-pair.md)。

> E216一次CPU encoder字节哈希和192项metadata观察仅用于检查成本定位；组合包含分项，不与分项相加、不绘成GPU速度比、真实gate下界或模型质量/梯度收益。见[R058](records/2026-10-12-checkpoint-cpu-decomposition.md)。

> E215保存一次原预算初始化与四个后迁移阶段/partial；仅作执行器诊断，不绘为GPU采样加速比、动作质量或梯度收益。见[R057](records/2026-10-12-observed-model-init.md)。

> E214为当前CPU组件ABBA配对；保存不利块和全部样本，不绘为完整GPU速度或模型质量。见[R056](records/2026-10-12-metadata-pair-cpu.md)。

> E213为当前CPU组件计时与未接线phase计划；不绘为完整native gate/GPU速度或质量收益。见[R055](records/2026-10-12-hash-resource-cpu.md)。

> E212仅有一次初始化与分段/停止诊断；3→1为native检查次数减少，不绘为GPU采样加速比、质量或梯度收益。见[R054](records/2026-10-12-hash-guard-model-init.md)。

> E211仅保存初始化阶段与资源停止诊断；Torch4.629秒及编码器未配对区间不绘为GPU采样加速或质量收益。见[R053](records/2026-10-12-comspec-model-init.md)。

> E210仅保存初始化配对QPC与held等待/关闭诊断；27.421秒不绘为GPU采样加速或质量收益。见[R052](records/2026-10-12-repaired-model-init.md)。

> E209只确认CPU语义与门数量5→1，不绘GPU加速或质量/梯度收益图；实际阶段计时须等待原生结果。见[R051](records/2026-10-12-model-init-repair.md)。

> E208仅新增初始化执行器和期限FAIL证据：12新控PASS不替代模型初始化成功；forward/CUDA终态未知，不绘模型质量、GPU速度或梯度收益图。材料阶段计时只用于工程瓶颈定位。见[本轮事实](records/2026-10-12-debug-model-init.md)。
> E207的209组保存事件只可展示原CREATE/EXIT/Continue配对及角色协议；成员接口使用synthetic生命周期投影，原actual census没有epoch桥接，不与事件作逐点耗时图。无新原生目标或GPU计时，元数据PASS不作论文质量、效率或梯度结果图。见[事件与时间范围](records/2026-10-12-native-process-role-ledger.md)。
> E206的30次class9历史峰、442顺序RSS和8帧截断栈仅用于CPU执行器诊断：commit峰1024.020MiB不是current或OOM因果证明；RSS合计峰358.699MiB非硬上限。209 ndjson为preContinue快照，最终receipt保存postContinue/EXIT关闭；journal预编码时间未知，不作跨对象perf_counter耗时图。4.210秒不作GPU效率、质量或梯度图。见[现场与计时范围](records/2026-10-12-torch-import-failure-evidence.md)。
> E205三进程CREATE/EXIT和5条worker日志只可用于执行器诊断流程；4.745秒受debug/audit干扰，跨worker/parent perf_counter无保存epoch桥，RSS峰360.090MiB不是commit测量或硬上限。不作GPU效率、质量、梯度或E204具体根因图。见[原生配对与计时边界](records/2026-10-12-torch-import-cpu-processes.md)。
> E204两轮材料核验共81.494秒、model材料额外复验99.975秒、原生FAIL195.786秒仅用于执行器诊断；来源清单和缓存条件未控制，不能与E201绘成严格同比提速或GPU采样收益。阶段有嵌套，不能重复相加；没有新动作、质量或梯度图。见[原QPC范围](records/2026-10-12-guard-fastpath-model-init.md)。
> E203四范围各64组保存原始duration，组合CPU均值25.429→11.003ms只用于工程诊断；组合含内部三项，不重复相加。进程结果为完整self观察，不能标为单次NT调用或GPU采样耗时。无新质量/科学效率图。见[计时范围](records/2026-10-12-guard-fastpath-cpu.md)。
> E202读/SHA、身份、ppid及目录64组配对只可用于CPU工程瓶颈诊断；2.974秒和候选67.95%下降不绘为原初始化、模型采样成本或GPU加速比。嵌套ppid已经包含在self进程计时，不能叠加；无新科学动作、质量或梯度图。见[计时范围](records/2026-10-11-material-guard-cpu-cost.md)。
> E201两轮材料核验115.415/115.513秒、外层241.325秒和68.957MiB所属树RSS只用于原生初始化失败定位；阶段时间包含读取/SHA/身份/资源guard总体开销，尚无分项归因，不能绘成模型采样成本、GPU提速或质量/梯度收益。见[阶段事实](records/2026-10-11-native-model-init-progress.md)。
> E200的240.402秒超时、52.722MiB所属树RSS和CPU文件元数据比较属于初始化失败诊断，不能绘作模型采样成本、GPU提速或质量收益；没有新的科学动作、质量或梯度图。见[失败及CPU核查范围](records/2026-10-11-native-model-init.md)。
> E199原生6.531秒、STOP前起5.028秒观察超时及5.039秒观察退出码2只用于单次强制停止诊断；不绘成GPU效率、模型成本、显存释放或最坏停止时延保证，没有新的科学动作、质量或梯度图。见[范围](records/2026-10-11-native-forced-stop.md)。
> E198的17.629秒CPU停止任务、52.634毫秒观察和119.854毫秒确认退出为单次所属STOP诊断，不绘成GPU效率、模型成本或最坏停止时延保证；无新科学动作、质量或梯度图。见[范围](records/2026-10-11-native-owned-stop.md)。
> E197原生15.509秒与48.184MiB所属进程树RSS仅为资源监测诊断，2,327B日志及句柄关闭不能绘成GPU效率/显存回收收益；没有新动作、质量或梯度图。见[范围](records/2026-10-11-actual-native-resource-monitor.md)。
> E196只有源码加载与接线诊断；26项CPU控制及9源字节核对不能绘成GPU效率、质量或梯度图。没有新的模型动作或采样计时。见[范围](records/2026-10-11-exact-inference-source-loader.md)。
> E195的原生CPU完整6600/33/2、68.546秒、53.836MiB与句柄关闭仅用于执行器诊断，不绘成模型成本、加速或显存回收收益图；没有新科学动作或梯度输出。见[范围](records/2026-10-11-native-cpu-full-reference.md)。
> E194只有Python引用与异常生命周期诊断；4例模拟cache/sync及约2–4毫秒CPU清理不绘成显存回收或GPU效率图。没有新科学动作或质量/梯度输出。见[证据边界](records/2026-10-11-owned-backend-cleanup.md)。
> E193只有完整CPU调度与异常/清理诊断；CPU耗时与合成STOP约1秒不能绘成模型效率或物理停止速度，没有新的真实模型动作、GPU计时、质量或梯度图。见[诊断范围](records/2026-10-11-full-cpu-dispatch-lifecycle.md)。

> E192没有新模型动作或GPU采样计时；CPU资源停止秒数不绘成科学收益。见[本轮证据](records/2026-10-11-live-monitor-resource-stop.md)。

> E191仅执行器退出证据，未新增GPU采样计时或动作输出，不绘成科学收益。见[本轮证据](records/2026-10-11-native-close-integration.md)。

> E190只有原CPU交接及关闭复核失败证据，没有GPU采样计时或动作输出，不绘为模型效率/质量收益。见[实际边界](records/2026-10-11-native-entry-capability.md)。

> E189只有真实条件bank输入审计和CPU材料读取耗时；没有25/50步模型输出或实测效率图，不绘为速度/质量收益。见[本轮边界](records/2026-10-11-full-job-entry-material.md)。

> E188的raw checkpoint读取耗时与私有synthetic reference/timing计数只支持材料/文件接线验证；没有新纯模型质量或实测采样效率图，不能画成25步速度收益。见[实际范围](records/2026-10-11-full-material-reference-files.md)。

> E187的2.0305381秒原CPU STOP与0.0284771秒清理仅是执行可信性证据；没有新的模型采样质量/效率图，不能绘成25步速度收益。wrapper失败原件与离线关联分别标注。见[实际范围](records/2026-10-11-direct-runtime-cpu-stop.md)。

> E186的72CPU控制和一次conhost启动拒绝/清理只支持工程准备与负终态；没有新采样输出或质量/效率图，0.2244850秒启动拒绝不能标成采样成本、2秒STOP证明或加速收益。见[实际范围](records/2026-10-11-full-native-supervisor-cpu-rehearsal.md)。

> E185为执行器/准入/逐窗持久化的CPU准备；108项当前有效控制通过，33/51窗合成数组不能作为质量或效率图。真实模型调用0，未新增质量图或实际加速结论。见[CPU范围](records/2026-10-11-full-sampling-executor-preparation.md)。

> E184已取得单一冷首窗真实成本200calls/14.619秒和allocated643.642MiB；本次无质量评分、完整reference/timing或比较加速图，容量线性估算不能画成实测收益。见[实际成本和范围](records/2026-10-11-development-sampling-cold200-actual-cost.md)。

> E183仅验证最终监督结果与文件准入的关联，8组349新CPU检查通过；真实GPU/模型调用0，没有新质量或成本图。后续须以实际cold200及完整参考的原始结果作图。见[当前范围](records/2026-10-11-final-outcome-admission-joins.md)。

> E182当前9组321CPU检查通过，生产QPC契约已完成CPU接入；真实原生/GPU/模型调用0，无新采样成本或质量图。E181独立CPU夹具时间仍不能作RK4/50耗时。见[当前覆盖与实际链前置条件](records/2026-10-11-production-qpc-clock-integration.md)。

> `article/figures/` 当前每组图通常同时保留 PNG 和 PDF。论文排版优先使用矢量 PDF，预览与沟通使用 PNG。

> E180生产元数据接入通过CPU检查，但真实链wall2.015秒超原2.010秒门，cost未启动；没有新成本或质量图。停止执行时间不能填作RK4/50推理耗时，后续须关联实际采样输出/计时。见[当前范围](records/2026-10-11-development-sampling-metadata-integration-and-wall-timing.md)。

> E178仅新增执行器、停止和启动身份元数据证据，模型调用0，没有新的质量/采样成本图。旧设备查询不可充当冷首窗计时；后续图须关联新版本实际模型输出与独立复核。见[范围](records/2026-10-11-development-sampling-producers-and-boot-identity.md)。

> **证据状态**：历史汇总主图由[`article/plot_figures.py`](../article/plot_figures.py)中的旧汇总常量绘制，不是第二份独立实测。与旧FGD/PCK相关的主图先按[R-071](records/2026-09-25-legacy-fgd-provenance-audit.md)核验模型身份、评估器与原始输出，未通过前只作历史草图；E165新开发图直接关联已保存输出的新统计，适用范围单独列明。

| 暂定图号 | 文件主名 | 一句话结论 | 计划位置 | 状态 |
|---|---|---|---|---|
| 图4.19（开发讨论） | [PNG](../logs/e316_parameter_information_gap_20261016/parameter_information_gap_v2.png) / [PDF](../logs/e316_parameter_information_gap_20261016/parameter_information_gap_v2.pdf) | 六聚合响应近零仍有区域响应 | 4.19参数信息缺口 | 原真实参数文件/CPU核验，PNG视觉通过；v2仅调整图例，PDF同画布未额外渲染，见[R002](records/2026-10-16-real-parameter-regional-information-gap.md) |
| 图4.18（开发讨论） | [PNG](../logs/e315_left_finger_failure_20261016/left_finger_failure_attribution_v2.png) / [PDF](../logs/e315_left_finger_failure_20261016/left_finger_failure_attribution_v2.pdf) | 聚合惩罚一阶下降仍可牺牲已越界整段 | 4.18失败归因 | E-315；PNG视觉核验，v2只修首版指数缺字；无新输出或训练，见[R001](records/2026-10-16-left-finger-first-order-sacrifice.md) |
| 理论图E291（讨论补充） | [相对活动损失边界](../logs/e291_activity_objective_audit_20261014/activity_boundary_v1.png) | 静止预测驻点与quiet目标恒定惩罚 | 目标可行性讨论 | 解析公式/324导数核对、PNG视觉通过；[PDF](../logs/e291_activity_objective_audit_20261014/activity_boundary_v1.pdf)未额外渲染，曲线不是动画输出，见[R023](records/2026-10-14-relative-activity-objective-boundary-audit.md) |
| 开发图E290（新版4.10） | [真实重建消融](../logs/e290_reconstruction_trial_review_20261014/reconstruction_ablation_v1.png) | 重建近基线，全8更压缩且右臂代价，四阶段保留 | 有限学习局部反例 | 实际raw/CPU990行/完整权重核验、PNG视觉通过；[PDF](../logs/e290_reconstruction_trial_review_20261014/reconstruction_ablation_v1.pdf)同画布未额外渲染，历史参照/同片同seed/重叠/非统计等价，见[R022](records/2026-10-14-reconstruction-rollout-ablation-result.md) |
| 开发图E288（未入正文） | [自身动态与活动取舍](../logs/e288_rollout_quality_tradeoff_20261014/quality_tradeoff_v1.png) | 原匹配误差收益伴随低自身jerk、手指/表情活动不足，三阶段全部保留 | 拟4.10有限学习负结果 | 原始6单位/432组能量及另一实现1728标量复算、PNG视觉通过；[PDF](../logs/e288_rollout_quality_tradeoff_20261014/quality_tradeoff_v1.pdf)同画布导出未额外渲染；同片同seed重叠/作者自检/非自然度，GT=1非新门槛，见[R020](records/2026-10-14-rollout-learning-tradeoff-and-paper-transfer.md) |
| 开发图E173（暂未入正文） | [六来源25/50质量与分层采样](../bvh_output/official_diffsheg/e9_six_source_cpu_summary_v1/figures_cpu_v1/six_source_quality_cost_v1.png) | 六来源误差、手指活动与接缝/段内GT尺度，原batch2/4计时分别展示 | 积分步数质量/成本开发讨论 | **独立审核JSON、实际PNG视觉检查通过**；[同画布SVG](../bvh_output/official_diffsheg/e9_six_source_cpu_summary_v1/figures_cpu_v1/six_source_quality_cost_v1.svg)未另行渲染。6train片/4speaker/嵌套种子，无CI、跨batch统一提速或正式非劣；见[记录](records/2026-10-11-e9-six-source-cpu-quality-summary.md) |
| 开发图E172（暂未入正文） | [原四片25/50质量与采样成本](../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/figures_cpu_v2/quality_efficiency_overview_v2.png) | 单次采样节省49.63%，逐来源误差变化小但手指jerk/接缝/段内问题保留 | 积分步数开发讨论 | **审核JSON来源、PNG视觉检查通过**；[同画布PDF](../bvh_output/official_diffsheg/e9_batch4_quality_first_v1/figures_cpu_v2/quality_efficiency_overview_v2.pdf)未额外渲染；四开放train片/嵌套种子、无CI或端到端效率；首版布局问题及产物保留，见[记录](records/2026-10-11-e9-batch4-closed-loop-quality-comparison.md) |
| 开发图E165（暂未入正文） | [旧E14联合质量与解析NFE](../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/quality_nfe_figure/solver_quality_nfe.png) | 固定历史的25/50/100步若干合并质量差异小，不能推导E9闭环非劣或实测加速 | 积分分辨率开发讨论 | **归档输出重评分、独立复算与PNG视觉检查通过**；[PDF](../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/quality_nfe_figure/solver_quality_nfe.pdf)，12train片/4speaker/4offset，同历史而不回灌；NFE是解析调用量，见[记录](records/2026-10-11-research-focus-and-quality-profiles.md) |
| 开发机制图E151（待正文编号） | [末轮路径四对完整曲线](../bvh_output/official_diffsheg/final_resampling_counterfactual_v1/path_comparison.png) | 异常点下降但仍有约80°步幅，需结合完整手指/接缝回归判定候选失败 | 实验负结果讨论 | **原始输出生成，CPU数值与视觉检查通过**；四对12秒、无平滑、各面板纵轴不同；非最终泛化或FM贡献，见[记录](records/2026-09-27-official-final-resampling-counterfactual.md) |
| Fig. 3-1 | [PNG](../article/figures/v5_a_joint_velocity_architecture_v1.png) / [PDF](../article/figures/v5_a_joint_velocity_architecture_v1.pdf) / [SVG](../article/figures/v5_a_joint_velocity_architecture_v1.svg) / [图源](../article/figures/v5_a_joint_velocity_architecture_v1.mmd) | 一次联合场中的表情先行、默认SG及训练/完整生成的区别 | 3.6 网络结构 | 已源码绑定并完成PNG/PDF视觉核验；SVG结构验证，非质量贡献；见[R004](records/2026-10-16-principal-method-figure-delivery.md) |
| Fig. 4-1 | `main_comparison_unified` | 旧FM_aa_velAcc/DDPM_v2归一化轴角消融草图，不等于FM_v6/DDPM_v1主对比 | 4.3 主实验候选 | **暂不入正文**；旧checkpoint/指标空间/样本未绑定 |
| Fig. 4-2 | `physical_constraints_ablation` | 展示 Vel/Acc 约束的消融变化 | 4.4 物理约束消融 | 已生成，待统计显著性说明 |
| Fig. 4-3 | `rotation_representation_comparison` | 旧轴角/6D数字硬编码草图，不能直接证明表示的精度-多样性权衡 | 4.5 表示消融候选 | **暂不入正文**；旧6D权重epoch、原日志与指标口径未绑定，标题“Joint Position Accuracy”亦非当前SO(3)指标，见[R-079](records/2026-09-25-legacy-6d-ablation-admission-audit.md) |
| Fig. 4-4 | `step_ablation_fgd` | 旧FGD逐步数组硬编码草图 | 4.6 步数消融候选 | **暂不入正文**；原评估器/逐clip输出缺失 |
| Fig. 4-5 | `inference_speed` | 旧表速度/FGD硬编码可视化，不是独立实测 | 4.7 效率候选 | **暂不入正文**；需同负载原始日志与评估器绑定后重绘，见[R-070](records/2026-09-25-legacy-speed-claim-trace.md) |
| Fig. 4-6 | `training_speed` | FM与DDPM旧耗时硬编码，DDPM为推估 | 4.7 效率候选 | **暂不入正文**；推估不能画成实测对比，见[R-070](records/2026-09-25-legacy-speed-claim-trace.md) |
| Fig. 4-7 | `one_step_postprocess` | 展示 1-Step 后处理的平滑度权衡 | 4.8 实时管线 | 已生成，待指标定义 |
| Fig. 4-8 | `unified_all_metrics` | 多指标总览 | 4.3 或附录 | 已生成，评估是否信息重复 |
| Fig. 4-9 | [`v5_training_tradeoff_known100`](../article/figures/v5_training_tradeoff_known100.png) | E4/E9/E14在已知五片四说话人100窗自身历史纯输出上的手臂jerk、姿态、速度、幅度与全脸误差取舍 | 4.6.3 有界续训诊断 | **已入阶段性正文，非正式主图**；[PDF](../article/figures/v5_training_tradeoff_known100.pdf)、[可复现脚本](../article/plot_v5_training_tradeoff.py)直接读E-094/E-095保存汇总，强制核对E9共同基线；[来源复核](records/2026-09-26-v5-known5-source-provenance.md)；PNG/PDF视觉核验通过，不能作独立确认或自然度证据 |
| Fig. 4-10 | [`v5_late_lr_physical_spectrum_known5`](../article/figures/v5_late_lr_physical_spectrum_known5.png) | E9/E14同五片四说话人上低、中、高频的手臂绝对物理速度RMS，显示降LR仍有高频残差 | 4.6.3 有界续训诊断 | **已入阶段性正文，非正式主图**；[PDF](../article/figures/v5_late_lr_physical_spectrum_known5.pdf)、[可复现脚本](../article/plot_v5_late_lr_physical_spectrum.py)读取[E-129归档](records/2026-09-26-v5-late-lr-physical-spectrum.md)；[来源复核](records/2026-09-26-v5-known5-source-provenance.md)；五链散点非置信区间，PNG/PDF视觉核验通过，不能作独立确认或感知质量证据 |
| 备选 | `fgd_comparison` | 旧 FGD 主对比常量草图 | 附录或删除 | **暂不入正文**；不是独立FGD证据 |

## 图表交付检查

- 图中字号、单位、颜色和小数位统一。
- 图注能独立说明数据集、模型、采样设置和 `↑/↓` 含义。
- 正文先引用再出现图，且明确写出读图结论。
- 数据可由脚本和固定输入复现，不手工修改图中数值。
- 彩色与灰度、屏幕与打印均可辨识。
