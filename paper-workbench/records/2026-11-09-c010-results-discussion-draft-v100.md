# C-010 结果与讨论 v100：原生条件机制的证据分级与研究优先级

2026-11-09。完成 ONE_NATIVE_CONDITION_CAUSAL_EVIDENCE_PRIORITY_SYNTHESIS，接续[v99](2026-11-09-c010-results-discussion-draft-v99.md)。[证据入口](../../logs/c010_native_condition_causal_priority_synthesis_JSON_20261109_v1/final_state.json)、[绑定](../../logs/c010_native_condition_causal_priority_synthesis_JSON_20261109_v1/input_bindings.json)、[竞争机制表](../../logs/c010_native_condition_causal_priority_synthesis_JSON_20261109_v1/competing_mechanisms_and_discriminators.json)。只整合合法旧摘要、冻结源和原作者方法身份页，无新统计/模型/数组/梯度/远端。

## 本轮结论与减少的不确定性

**v94–v99建立了机制的可能性与反例，没有把任何数值或随机舍入机制识别为实际E9主因。当前优先问题是已观测的“桥上九项风险进步没有传到完整自由生成质量”，不是继续扩展无实证优先级的舍入支线。** 这是研究问题排序，不是证明目标错了、曝光偏差单独致因、容量不足或sampler梯度有效。

本轮另澄清质量范围：近期解析记录的pose/amplitude/expression NOT_MEASURED表示**该轮没有新质量测量**，不是否认I/AT已测过姿态、幅度、命名表情与world-hand代理。实际naturalness未测、coordination未建立及原neural最终RNG/flags未知仍保持。

## 1. 直接实证：已有训练发生且固定风险确实进步，完整质量门失败

基线仍为[讨论v5](2026-11-08-c010-results-discussion-draft-v5.md)和[完整I/AT结果](2026-11-08-c010-antithetic-full-panel-final-result.md)。一个固定训练日程配对，I/AT各755更新，均完整九项、每微批双分支；I为独立Z1/Z2、AT为Z1/−Z1，第一分支BN/其它RNG提交规则匹配。5开放来源、4身份、2推理seed，共10例/轨；不是多个训练重复或独立坐标人群。

原固定train风险E9/I/AT为258.822605/218.670058/216.927505；development为306.185756/263.588077/262.005917。这里直接引用旧数值，不重算均值/百分比。左臂jerk相对E9下降约6.40%/9.00%，但两臂幅度误差均退化；姿态与其它成本混合。I/E9、AT/E9、AT/I退化1115/1039/1268个（各2890相关坐标），全部REGRESSION_STOP。旧表情870、world-hand520坐标及所有正负原值保留，不用较少退化计数晋级。

[v49](2026-11-09-c010-results-discussion-draft-v49.md)已经读回train/development×no_prefix/GT20四层：原九项及每个分项的层均值都E9>I>AT。因此“所有风险收益只来自GT前缀”以及“原时间/tail/Huber层均值实际更差、只是FM掩盖”这两个强版本均被已有证据否定。此结论不扩成每source/window/t/noise都改善，也不证明原目标充分正确。无前缀风险仍在Y/Z线性桥，不等于cold RK4实际访问状态或生成history。

## 2. v94–v99可以支持什么，不能支持什么

| 机制 | 已建立的参考层面 | 实际E9证据与判决 | 真正需要的区分证据 |
|---|---|---|---|
| predicted E丢相关信息 | v94可逆理想FM正例与有限folding反例；target-law充分性弱于全状态逆 | actual充分性/相关别名未测；不能用同维或clean预测名称判定 | 固定完整G/A下实际raw E与C的目标相关law/risk差；碰撞本身不够 |
| rounding/cancellation是重要原因 | v95精确算术别名/保信息例；v96正概率风险；v97严格正却可趋0 | actualdtype/fusion/operand误差及物理中介未识别；降优先级 | 先固定实际状态/交付FE，认证native算术差与大小，再有独立下游/完整质量证据；高精度重跑整个model会混入场变化 |
| 原native SR/shared RNG致因 | v98单次信息两向例、v99时间相关两向全九项例与adaptive边界 | 冻结C没有新提议的SR hook，actualdraw law未测；原flags未知不证明该机制存在 | 首先要有该随机通道实际存在的直接源/运行证据，不能把新增SR干预当旧因果观测 |
| 低risk/jerk足够联合改善 | 多个反例取消普遍保证 | I/AT完整门直接否定本panel充分性 | 保持全部姿态/幅度/表情/成本保护，不能设单一loss/jerk替代门 |
| 剩余优化/目标/表示/访问分布/积分折衷 | 多机制可以共存 | finite-bank优化进步已观测，具体原因仍不可排概率或算份额 | 针对声明的完整采样物理目标，需要来源正确的方向信号或匹配干预；一例响应仍非联合质量证书 |

这张表不是互斥模型的posterior ranking。尤其，v99共享draw的共同偏移或两非精确帧例不代表I/AT755步或E9的真实噪声形态。代码/CPU通路、文献概率界和手工law都不能填实际根因空格。

## 3. 四种“noise”不得互换

1. **训练Gaussian配对Z**：I/AT识别有限估计器配方的终点效果；clip/Adam和训练轨迹非线性，不能归为方差唯一中介，也未测整个755步方差降低比例。
2. **推理Gaussian seed**：有限panel两seed不是训练估计噪声或SR随机数。
3. **prefix/context augmentation**：GT20_std002/no_prefix风险层与cold self-history不是同一个状态/标签联合law；已完成分层不重做。
4. **算术rounding与运行RNG状态**：没有本轮实际误差/相关性测量；原最终host flags UNKNOWN继续保留，后续JSON成功不回填。

“都叫noise”不足以运输因果解释。原SR的单次算术无偏、full9参考风险及训练AT干预也没有自动转换关系。

## 4. 研究方向选择：先筛来源正确的完整采样方向信号

直接观测缺口使“怎样把物理目标方向接到完整采样结果”比继续细化未证实的舍入机制更值得优先。这里只选择原始方法筛查，不新建reward、不默认教师或实现。候选[DRaFT原组织页](https://deepmind.google/research/publications/51081/)和[AlignProp原作者页](https://align-prop.github.io/)已确认身份：它们研究通过采样过程回传可微reward，也有截断/checkpointing等变体。**尚未完成原文/固定源码/资源兼容性核验**，不引用其图像reward结果作为动作证据。

原生源已给出具体障碍：FlowMatching.sample166和sample_with_inpaint224有torch.no_grad；transformer795–809有C.detach。直接调用推理入口并不形成full-value参数梯度，忽略producer链也不自动是声明终点目标的正确梯度。原50步RK4每窗200joint调用、generated history、60帧组装、prefix mask、rotation/postprocess与BN/RNG/EMA都必须纳入，而非只看末几步一个proxy。

[已关闭的访问状态标签审查](2026-11-08-c010-visited-state-target-validity.md)仍有效：把Z−Y直接搬到S_t不是原FM无偏误差目标。sampler-path物理终点目标是另一泛函，不得借新名字重开该probe、旧反馈教师、MotionCritic单分数或删辅助项。

未来一个matched native-forward、明确物理sample objective的方向检查，原则上可以否证某方向是否局部降低该目标；本轮没有执行、设计运行合同或认证该梯度。单个方向正确仍不保证幅度分布、全姿态、表情、自然度与协调，也不自动授权训练。新方法若只优化任意reward、截断代理或需要未认证teacher/资源，应拒绝直接迁移。

## 5. 收益、代价、状态与唯一下一

本轮减少的是**机制证据等级、noise身份及研究优先级的歧义**：既有panel不能选择数值/SR原因；两个廉价强解释已由旧证据排除；数值支线不再无优先级扩展，转向与观测缺口直接相连的原始方法问题。没有新动作改善、机制责任份额或可执行修法。

原九项保持：FM1000，G velocity1000/tail250/acceleration500/jerk100，E velocity1000/acceleration500/jerk100，Huber100；192分母、mask/known U/SO(3)、原RK4-50及默认推理不动。原六比较17340 costs/30 cores/全部REGRESSION_STOP、I/AT755与H_P_DEFICIT_ONLY=false保持。继承quality字段仍指本轮无新测量；合法旧pose/amplitude/face/world-hand实测在单独证据中保留。naturalnessNOT_MEASURED、coordinationNOT_ESTABLISHED、producer_authenticated=false、runtime_admissionNOT_EVALUATED均未变。

原neural最终RNG/flags、IO11/observer、旧32MiB/180s/helper身份、v79真实退出/资源、v83超时STOP/身份/RSS/IO、v92stage r/h/组装质量、v93score、v94充分性、v95实际数值、v96相关质量、v97实际份额、v98SR效果/状态、v99joint-law/传输未知全部保留，不以synthesis清除计数。AR1/弱核/三角/BN/prefix与旧v79/v83准备保持关闭，无patch/plan/retry/v2/regrant。

628条历史绑定、40条本轮来源逐字节SHA核验，重复保留。只复制既有summary原值，无新均值、差值、百分比、原行聚合、评分或图表。模型/数组/AD/模拟/训练/远端均0，研究计算/实验准备/LAN传输各0秒；本地读源、已有JSON/文档、原作者身份页与综合分析非零，整轮墙钟未完整计量。未用旧3小时余额开启新批次。未来方法须完整计forward/backward/截断重算、history/BN/RNG/EMA、参数/activation/RSS/显存/FLOPs/IO/时延、准备传输及全部物理代价；条件训练授权并非永久禁训，但需新证据与完整有界合同。

**唯一下一 ONE_SAMPLER_GRADIENT_PHYSICAL_OBJECTIVE_PRIMARY_SCREEN**：一次至多DRaFT/AlignProp两原文及可得官方固定源筛查，核验完整/截断采样梯度、目标语义、checkpointing/重算、native no_grad/C.detach/history/RK4与全部质量/资源成本。只判一个来源正确的物理方向信号假说，不将reward或梯度norm当联合门，不实现、不跑模型/数组/AD/远端/训练、不激活预算或准备队列。
