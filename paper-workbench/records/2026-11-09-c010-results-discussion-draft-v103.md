# C-010 结果与讨论 v103：完整采样梯度的既有覆盖、真实失败与研究去重

2026-11-09。完成 ONE_EXISTING_FULL_SAMPLER_GRADIENT_EVIDENCE_RECONCILIATION，接续[v102](2026-11-09-c010-results-discussion-draft-v102.md)。[证据入口](../../logs/c010_existing_full_sampler_gradient_evidence_JSON_20261109_v1/final_state.json)、[覆盖矩阵](../../logs/c010_existing_full_sampler_gradient_evidence_JSON_20261109_v1/coverage_matrix.json)、[直接复制的旧元数据](../../logs/c010_existing_full_sampler_gradient_evidence_JSON_20261109_v1/existing_metadata_excerpts.json)、[判决与边界](../../logs/c010_existing_full_sampler_gradient_evidence_JSON_20261109_v1/causal_and_reuse_decision.json)。只读合法记录/必要标量元数据及SHA，未打开旧NPZ/参数地图/权重或封存确认输出，未重跑研究。

## 本轮结论

**本仓库已完成过完整四窗实时目标、原九项CFM与BN生命周期的高精度组合梯度验证，并实际测试过有限Adam更新；完整八项rollout和重建消融均有局部质量负结果。不能把它们重新当成缺失工程或未做候选。** 研究缺口是有区别且可验证的联合纠错机制，不是再实现一次DRaFT式展开、再签发旧梯度门或将旧0.125配方改名。

可证伪命题分开处理：

- “没有完成的完整采样图/原训练生命周期是所选旧试验唯一未解障碍”被E283/E284/E286及后续真实更新证据否定。
- “固定八项各0.125完整rollout足以在已测局部单位保护联合质量”被E287的两案回归否定；重建型替代也由E290停止。
- 没有证明全采样目标普遍无效、FP32无法训练、FP64是部署方案或I/AT当前失败由某个历史精度点造成。旧证据只有其原父点/精度/样本/目标适用范围。

## 1. 覆盖矩阵：有梯度不等于目标或质量通过

| 阶段与原记录 | 实际单位/方向 | 已覆盖与真实失败 | 尚不能运输的结论 |
|---|---|---|---|
| [E055短步等价](2026-09-25-v5-activation-recompute-equivalence.md)、[E056扩展](2026-09-25-v5-activation-recompute-extended-gate.md) | v5 E4、train1000、GT20前缀、单34帧窗；提交区临时平方目标 | 1/4/8/16/32步普通/checkpoint输出与552参数/前缀梯度差0。首版共享opt临时标志被checkpoint提前停止污染；探针finally恢复后通过，旧失败保留 | 非E9完整物理目标、非四窗/Adam质量；探针安全包装不自动是生产修复 |
| [E057单窗50步](2026-09-25-v5-activation-recompute-50-step-gate.md) | 同E4/单窗、RK4-50/200场、临时平方目标 | 原no_grad与checkpoint输出差0、梯度有限，重算峰1328.86MiB；未建普通50步反向图 | 不能宣称50步普通/checkpoint梯度等价，更不能外推四窗训练内存或动作收益 |
| [E266输出叶隔离](2026-10-13-saved-trajectory-endpoint-gradient-isolation.md)、[E267–269共享几何](2026-10-14-shared-geometry-gradient-and-precision-diagnosis.md) | 旧完整60帧输出作为叶；无模型参数VJP | FP32 GPU叶坐标门1处失败；共享几何的局部相消与求和位置敏感有实测；FP64叶自洽不等于旧FP32参考通过 | 非新轨迹/参数梯度/更新效果；不能把1个叶点当全部156M误差或抖动责任份额 |
| [E271固定cotangent控制](2026-10-14-real-rk4-seed-and-reference-precision-control.md) | E9单冷窗30提交；固定存档输出方向，真实网络VJP | 提高CPU参考/seed求和精度仍未消除FP32超差；两外部求和不能单独修复原门 | 存档方向不是在新生成轨迹上计算的实时目标 |
| [E274差量](2026-10-14-real-rk4-float64-delta-control.md)、[E275组合](2026-10-14-real-rk4-float64-weighted-combination.md) | E9单窗、隔离Double网络/轨迹、固定cotangent | 完整156M差量/组合在原描述容差通过；保留原F32噪声/时间工厂及特征值边界 | 不是完整四窗实时损失，不能覆盖原FP32负门 |
| [E279冷实时参考](2026-10-14-true-full-cold-live-weighted-reference.md)、[E281自身历史参考](2026-10-14-true-full-self-history-live-weighted-reference.md) | 同Scott/seed；cold60及self40+20，真实新轨迹八项loss，内部历史保梯度；self图外warm | 各1联合+8分项VJP，全552/156042224容差超差0；cold8800/self9200场；两例只是同片同seed的两单位 | 非独立全图审查；不证明FP32相同、正式训练或感知质量。self warm不反传不能写成全70帧端到端 |
| [E282组合成本](2026-10-14-original-two-branch-self-history-combined-cost.md)、[E283 self](2026-10-14-original-two-fresh-branch-self-history-reference.md)、[E284 cold](2026-10-14-original-two-fresh-branch-cold-reference.md) | 每条fresh路径各实际train CFM九项/sem→记录B1→消耗图→恢复B0/RNG/modes→eval完整rollout | E283/E284的original_total、rollout_weighted、total三门均全156M超差0；原CFM逐位一致，aux/total仅容差一致。完整组合weighted地图有CPU核验，其余全图未独立重算；阶段明确关闭 | C.detach等实现约定下的AD一致性不能冒称所有数值前向依赖的有限差分总导数；0.125是工程值非最佳权重；不再衍生同类等价门 |
| [E286真实执行器/Adam/BN](2026-10-14-real-paired-executor-adam-and-bn-validation.md) | 原E9/Adam1510、隔离Double，真实梯度赋值/clip0.5与B1一次提交 | 第三版完整验收通过，0次step；5204场/6VJP、实际Adam常驻资源，旧导出/清理失败保留 | 有Adam对象/clip不等于已经更新，零更新不能填真实训练质量 |
| [E287四更新试验](2026-10-14-four-update-local-rollout-paired-trial.md) | 两组各2次Adam，到1512；原九项 vs 加八项各0.125；cold/self新纯输出 | 实际更新4，8804场/6VJP。cold33/173、self40/157回归，两案LOCAL_REGRESSION_STOP；全身pose/导数误差有收益，右臂/手指/表情活动有退化 | 不是未训练/工程占位，也不是当前I/AT的独立训练重复；不自动降lambda/改LR/扩大步数 |
| [E290重建消融](2026-10-14-reconstruction-rollout-ablation-result.md) | 唯一新组2次Adam，附加pose/face各0.125，其余新增rollout导数0；原CFM九项未删 | cold34/173、self57/157回归，两案STOP；7002场/4VJP；相比全八项新增压缩小但未合格。旧参考非同期，historical ambient RNG未恢复，原限制保留 | 不能据总量差分定位某个导数项因果份额，或把历史三组当同期三臂试验；该固定候选关闭 |

这里的“全链/完整”始终按原单位定义：cold首30+后3×10，self图外warm历史20+4×10新提交，内部history保梯度。不是随意短目标，也不是全部可能依赖均无detach。记录中的原始比对是指定实现AD路径和数值门；没有凭其补造当前E9数值总导数证书。

## 2. FP32 0/2、FP64 2/2与质量STOP并不矛盾

[E285精度决策](2026-10-14-precision-decision-and-local-paired-intervention.md)已明确：旧FP32实测cold的weighted/total失败，原original_total、输出、B1等相同；0/2是旧两单位准入覆盖，**不能写成cold和self都已实测失败**。FP64两个所选单位通过自己的数值门，不追溯改写FP32状态，也没有改默认模型/训练dtype。

FP64验收保留F32源噪声/格点/时间特征工厂，并作明确Double适配；它不是与FP32轨迹/Jacobian逐位同一的保证。局部相消、seed量化与外部求和控制支持限定的精度敏感性解释，不建立哪个kernel或哪种算术误差造成实际动作缺陷。v94–v99参考舍入推导不因此获得E9主因身份。

E287的`quality=NOT_EVALUATED`为正式晋升/感知边界，与已实测的330项局部物理筛查STOP同时成立；不能照字面说所有质量均未测。E290同理。当前I/AT的2890成本、E287的173/157旧局部门是不同面板，不能拼接计数、严重度、显著性或全局质量排名。

## 3. 可以作的因果解释与不能作的推断

E287在固定父点、Adam、精度、两更新顺序与状态规则下，附加完整rollout配方确实改变了终点；候选相对原损失基线既有物理收益，也有活动压缩和局部姿态/表情退化。这已是有限干预证据，强于“CPU接口成功”“梯度非零”或新论文图像reward收益，但仅识别当时完整配方的有限终点效应。

E290去掉六个新增导数项后强压缩显著减弱，支持该附加块与强压缩相联系；还同时改变辅助总量、clip/Adam及第二步历史，不能定位单项贡献。[E292](2026-10-14-centered-motion-direction-and-amplitude-conflict.md)已有输出层方向/幅度冲突解释，不能再将中心化重建或ES、CRPS、旧投影/质量锥当新方案。此次没有读取E292原梯度/数组或复算径向量。

I/AT v5仍是当前主基线：完整九项固定桥risk改善但完整生成门失败。两类既有证据共同限制“单靠更低风险/连续性loss或完整展开就足够”的充分性主张；**不同协议之间不能推导唯一共同中介、原因份额或总体目标错误**。E287单Scott/seed、重叠cold/self、FP64/LR2e-4和I/AT五开放source/两seed、FP32/LR2e-5的差异均保留。历史6更新不加到本轮或I/AT的更新计数里。

## 4. 成本与恢复证据的可复用边界

旧成本逐项保留而不相加为当前预算：E279 owner902.141s/8800场、E281 922.454s/9200场、E283 1021.500s/10202场、E284 1009.188s/9602场均包含参考反复VJP、加载、完整图读写/哈希等，不能当每步训练吞吐。E287 owner835.156s、4更新、RSS7.371GiB、allocated4.908GiB；E290 608.782s、2更新、RSS7.438GiB、allocated4.910GiB是各自有限试验实测，不是当前授权主机的资源认证或预算余额。

E283/E284记录B0/B1、模式/RNG与退出证据；E287记录真实step后B1一次提交、counter1512及关闭。作者CPU复核不等于独立研究者审查，未导出的完整original/reference/Adam地图没有独立重执行。E290还明确旧环境全局RNG没有恢复。任何这些记录均不能补认证已退出I/AT neural worker的最后host RNG/flags；相同字段名不等于相同进程身份。

本轮822条继承绑定（739+83，重复保留）及旧记录/明确元数据SHA核验，无重算旧统计、数组/参数VJP/模型/训练/远端调用。研究计算、实验准备、LAN传输各0秒；本地检索、JSON已存标量选择、SHA/文档综合和原始方法身份页查验非零，整轮wall未完整计量。一次minified JSON的Get-Content输出过大，随后改为显式键选择；未打开其raw/weight引用或据截断内容构造结论。没有重做已完成研究、签新grant或操作其它服务器。

## 5. 研究决定与唯一下一

本轮收益是纠正当前研究地图：单窗/全窗、存档方向/实时loss、同图/两fresh生命周期、零更新/真实更新、数值门/局部物理门已分开。此前的“完整路径方向/资源未知”保留计数，并附限定已解决范围；不清除旧未知，也不让旧记录的“下一”重新排队。局限是未取得任何新的动作收益或适用于当前训练的纠错方向。

**不重做E055–057、E279/281/283/284梯度/生命周期门，不重启E287全八项或E290重建配方，不扩旧预算，不自动降系数、换精度或扫描训练。** 当前完整九项与默认推理不改。自然度NOT_MEASURED、协调NOT_ESTABLISHED、producer_authenticated=false、runtime_admissionNOT_EVALUATED、所有v79/v83 STOP及neural/RNG/flags/IO11/observer、旧资源/身份、v92–v102未知原样保持。

唯一下一 **ONE_CONSTRAINED_POLICY_EXPECTATION_VS_CASEWISE_GUARANTEE_PRIMARY_SCREEN**：在“scalar reward不能替代逐例成本门”这一具体缺口下，仅核验[Constrained Policy Optimization，arXiv:1705.10528v1](https://arxiv.org/abs/1705.10528v1)的原始证明/实际算法与可得官方固定源，判明其约束对象、估计/近似误差、有限更新与native随机输入/确定性RK4映射的接口及全部成本。此轮仅确认该作者/版本身份，未读全文或宣称保证可运输；下一不得把期望约束写成2890逐例保护，不引未认证teacher、不把它包装为旧参数投影/质量锥重试。如果必要前提不成立就拒绝直接迁移。只做一次完整方法筛查，无新模型/数组/AD/远端/实现/训练/预算或接口准备队列，active_run=false。

原I/AT各755更新，v5退化1115/1039/1268、6比较17340 costs/30core、全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保持。原九项FM1000，Gvel1000/tail250/acc500/jerk100，Evel1000/acc500/jerk100，semantic Huber100及192分母/mask/known U/SO(3)/rawE保留；旧pose/幅度/表情/world-hand实测不被本轮无新测量覆盖。
