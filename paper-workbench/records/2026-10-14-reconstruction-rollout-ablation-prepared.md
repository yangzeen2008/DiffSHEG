# 重建型滚动监督消融：一个新增组、冻结历史参照

R-2026-10-14-021 / E-289 / D-239，2026-10-14。**已实现损失选择、受控执行器及可启动协议，CPU实际输出目标/协议审查通过；新worker与参数更新均0，协议尚未消费。** 该状态不等于新完整参数VJP已经通过或新候选质量合格。E287总实际更新仍4，八分量候选保持停止。

## 研究问题和最小干预

E287/E288发现平均pose和连续性收益伴随右臂、右手指及表情活动代价，但同时加入八分量无法区分rollout重建监督与新增导数块的作用。现在固定一个新组：原CFM训练总损失不变，只附加完整rollout的gesture_pose和face_reconstruction，各0.125，去掉另外六个rollout导数项。**原CFM里已有的时序项没有删除**，不能把这个组命名为“无导数训练”。

| 组 | 原CFM总损失 | 附加rollout姿态 / 表情重建 | 附加rollout速度 / 加速度 / jerk | 数据来源 |
|---|---|---|---|---|
| original_only | 保持 | 0 / 0 | 全0 | E287已完成原损失2更新组，冻结历史参照 |
| original_plus_rollout_reconstruction | 保持 | 0.125 / 0.125 | 全0 | 本次新准备，最多2更新，尚未执行 |
| original_plus_rollout | 保持 | 0.125 / 0.125 | 六项各0.125 | E287已完成八分量2更新组，已拒绝/不重跑 |

保留的两项没有改系数或重新归一化，不从范数/内积/质量结果搜索lambda，不加活动惩罚或输出修复。移除六项会改变辅助总权重及全局clip/Adam相互作用，这是当前干预的整体效果，**不是等范数消融，也不能归因到单个导数项**。

## 为什么只补一个组

三组全部重新加载/运行的粗估成本超过原20分钟窗口，重建组真实时间仍未知。为保留当前资源界限，本次不准备新6更新/30分钟试验，而以E287已经冻结的完整输出和起点作为两个历史参照，仅新增一组2更新。需要报告历史执行时段差异，不能声称三组同时重跑或新独立重复。若后续需要排除时间/环境因素，应另行冻结并授权同期对照，不能把它偷换成本轮范围。

新worker会重新加载相同E9完整encoder和保存Adam1510步/动量，完整Double模型及Adam内容hash必须等于E287两组共同初始值。输入bank/config/真实生产源码、随机种子、先cold后self、各2次更新、LR0.0002、clip0.5、BN提交/恢复保持。cold60与self40+20是同一个已见Scott片/seed144123的重叠单位，不是独立样本、泛化、多样性或自然度实验。

历史Python/NumPy/CPU/CUDA全局随机状态只保存hash，没有导出可恢复值，故新进程不能声称恢复相同全局RNG。新worker环境RNG明确设144123；实际CFM与每窗采样使用原有局部隔离seed契约。更新前新完整commit/warm/history必须逐字节复现E283/E284初始轨迹，不匹配即在更新前拒绝。局部种子和输出parity不等于历史全局hash身份，报告将保留两者区别。

## 新代码和保留的执行链

[固定八维配方](../../assets/experimental_rollout_component_recipe_e289_v1.py)只允许原损失/两重建/八分量三种名字及固定系数；[新真实collector](../../assets/experimental_rollout_reconstruction_kernel_e289_v1.py)复用原生产UniDiffuser与CFM、保存B1/恢复B0、完整RK4/50自由滚动及一次联合VJP，只改变附加目标选择。所有八个原始分量仍计算/记录用于诊断，反向仅消费选定两项；原源码不改。

[单组执行器](../../assets/experimental_rollout_reconstruction_executor_e289_v1.py)从E286 v3派生，实际load_runtime、完整Adam梯度赋值/clip/step/B1提交和native helpers AST保持；[生成器](../../logs/build_e289_reconstruction_executor.py)再次纯内存生成比对，与当前准备源码逐字节相同。构造时forked RNG、完整Adam原值lossless Double提升、B1在成功step后提交一次、grad清空，全部仍走已实测真实实现。新目标的完整模型VJP和真实更新尚未执行，不能用这些既有路径事实替代新运行终态。

同一原生QPC/Job/STOP/父硬停止、原Popen句柄物理关闭、Job空检查和日志/partial失败回执保留。单次消费/no自动重试；新fresh GPU/主机/磁盘预检在消费之前执行，而非沿用准备时的资源余额。准备和启动分开，默认入口不会自动运行validation或trial。失败没有完整worker回执时实际更新数UNKNOWN/null，stdout只能提供认证下界，不默认0，也不补跑。

## 固定新范围和输出判定

| 限制 | 固定值 |
|---|---:|
| 新实际Adam更新上限 | 2 |
| owner / worker / watchdog | 1200 / 1080 / 1105 秒 |
| CUDA allocated / owned RSS | 6 / 8 GiB |
| 启动前GPU / 主机 / 磁盘free | 8 / 16 / 8 GiB |
| metadata日志 / 原始未压缩reserve | 32 / 24 MiB |
| 单份推理权重总上限 | 1.5 GiB |
| 模型与Adam同时常驻组数 | 1 |
| 初始 / 梯度与更新 / 最终field调用 | 1800 / 3402 / 1800 |
| joint/audio/expression/gesture各自总调用 | 7002 |
| 参数VJP | 4 |

初始纯输出后先cold一次更新，再self一次；实际step后保存唯一第2步权重和重新生成完整两个纯输出，不能选择中间best或续训。末端历史参照和新输出都由同一CPU原指标模块评分，保持原330项完整组/区/幅度/范围口径和容差0。历史八分量vs基线的33/40回归必须复现；不借新组重开八分量候选。

主要判断是新重建组vs历史原损失基线：任何原profile回归即STOP；无回归且至少一个导数匹配误差改善仅记局部待复核；否则无连续性改善。新重建组vs历史八分量只是控制变量的描述性比较，即使相对一个已失败组更好，也不能替代基线门或自动进入pilot/长训。全部逐项收益/退化、活动原值和历史参照边界保留。

可推翻的观察：若重建组也出现活动不足，则新增rollout导数块并非该不足的必要解释；若保留两重建项的组相对八分量更保活动且守住基线联合门，只支持在该固定小干预下研究导数块作用，不证明单项根因或跨片稳定收益。所有比较均为描述性，无CI/显著性或总体概率结论。

## 本轮实际完成的验证

1. 标准库编译与结构审查：新模式/系数唯一、完整原CFM分支和真实Adam/B1/加载/helper AST保持，不构造Torch/模型/Adam。
2. 使用E287实际保存的初始、基线及八分量末端六个单位，在真实objective叶模块上计算重建组合与八分量组合；标量逐位复现旧八项顺序，两重建组合及直接计算的输出cotangent逐位一致。
3. 输出层18次VJP，保存12个完整Float64 cotangent数组、115200数值，全部shape/dtype/有限性复核；self暖窗history保持graph-free。输出梯度不证明完整网络梯度/跨窗图、参数更新或新质量。
4. 归档数据的恒等输入控制正确判无改善，旧八分量33/40回归保持。该控制使用真实旧数组，不是声称已生成新组结果。
5. 新实际资源准备预检通过，仅查询当前本机GPU资源，没有启动模型或训练；冻结协议57726字节/SHA c69a0dd47cea5ddcb8aced26575b729bc1fe0d9fc5ef49fbf6c7df3e99f25ff5。CPU审查确认7002调用/2更新/旧预算、协议未消费、没有request/worker/actual_outcome文件，原E287worker已退出。

本轮新增模型forward/参数VJP/实际更新0、checkpoint反序列化0，E287累计实际更新保持4。旧Float32门0/2、实验Float64隔离和默认配置保持，正式论文hash35f5e0aa…87112e17a保持，sealed输出未读。prepared不等于runtime-admitted；新组合的全参数有限性、完整调用数、真实更新资源与新末端质量仍须在唯一受控运行中检验。

## 下一项具体动作

本协议已可评审；按此前真实更新需明确开始的边界，**尚未启动**。下一项只是在本机执行这个唯一新组最多2次Adam更新、20分钟总窗口，复用两个已完成历史组；不需要启用远程GPU，不是6次更新或5轮试训。授权后先新鲜预检，再单次消费协议，失败/回归停止并保留，不能自增预算或重跑。

证据：[新固定提案](../../logs/e289_reconstruction_preparation_20261014/proposal_v1.json)、[CPU标量/cotangent验证](../../logs/e289_reconstruction_preparation_20261014/CPU_output_objective_review_v1.json)、[12完整输出cotangent](../../logs/e289_reconstruction_preparation_20261014/CPU_output_cotangents_v1.npz)、[标准库准备审查](../../logs/e289_reconstruction_preparation_20261014/stdlib_preparation_review_v1.json)、[准备协议CPU审查](../../logs/e289_reconstruction_preparation_20261014/prepared_protocol_CPU_audit_v1.json)、[受控准备协议](../../logs/e289_reconstruction_local_trial_20261014/protocol_v1.json)、[真实历史E287](2026-10-14-four-update-local-rollout-paired-trial.md)、[E288分解与论文稿](2026-10-14-rollout-learning-tradeoff-and-paper-transfer.md)。
