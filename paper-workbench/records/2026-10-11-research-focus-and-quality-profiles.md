# 回到论文问题：联合质量与采样计算量

记录：R-2026-10-11-006；实验：E-165、E-166；决策：D-117。用户询问当前工作的论文价值并授权继续后，本轮把重心转回生成质量、长序列连续性和效率。**新增的是已有输出的CPU统计与可视化，没有新采样、权重更新或正式主比较。**

## 工程工作的价值与推进顺序

E158–E164提供了可复核计算、状态恢复、成本边界和失败资料。合并反向的数值等价目前仍失败；这一结果限制该优化实现的使用，不能解释为流匹配模型质量失败，也不能证明滚动监督有效。工程检查是可信实验的支撑，不作为论文方法创新或质量收益。

下一项科学问题收敛为：**固定当前E9权重，RK4从50步减到25步时，完整自身历史生成是否保持联合质量，实际模型采样耗时怎样变化？** 先用推理对照取得质量—效率证据；合并反向与G0/G1暂列可选优化。完整两例等价任务仍是0/2，原失败和容差保持。将来检验滚动监督可以评估参照实现，但须另冻结目标、状态和实测成本；本轮未选择训练lambda、稀疏频率或批准更新。

## E165：已有RK4步数对照的联合重评分

复用E115同模型、语音、身份、归档生成历史及随机流的25/50/100步输出。权重是**E14 low_lr**，不是当前E9。12条已见train源片、4位说话人、偏移1/5/10/15，共48个局部续写；每条件评分480个提交帧。不同步数的结果不回灌下一窗，不能把这些窗口拼成完整新滚动链。

| RK4步数 | 解析场调用/窗 | 手臂/腕姿态RMS误差° | 手指姿态RMS误差° | 嘴/颌原系数RMSE | 手指速度/GT |
|---:|---:|---:|---:|---:|---:|
| 25 | 100 | 31.191757 | 16.179731 | 0.066281 | 1.078243 |
| 50 | 200 | 31.202199 | 16.189564 | 0.066348 | 1.065140 |
| 100 | 400 | 31.208508 | 16.161783 | 0.066264 | 1.070134 |

25相对50：合并手臂姿态误差−0.0335%、嘴/颌误差−0.1012%、手臂段内匹配jerk代理误差+0.3921%、手指速度+1.2301%。逐片例外保留：Solomon `3_solomon_0_61_61`手指速度+5.0779%、左手指+5.5195%、手臂段内jerk误差+1.3974%。因此，只能说这些固定历史局部窗口的若干合并指标变化小，**不能称25步整体非劣、实测加速两倍或可直接改E9默认**。

姿态为SO(3)测地角向量范数RMS。角速度采用局部旋转增量；其二阶差分为描述性jerk代理，不是协变几何导数。15Hz、提交端点20–29；jerk入口端点20–22、段内23–29。GT导数来自其自身完整窗口，没有硬拼生成历史与GT未来。旋转幅度以每窗提交首帧为参考，脸部幅度以10帧提交均值中心化；与E149的30帧幅度口径不直接合表。

原E115只记录整次205.111秒，不能拆出分条件预热/重复计时。100/200/400是由已绑定RK4源码得到的解析调用量；本轮CPU秒数也不作模型生成速度。

![旧E14固定历史下的质量与解析NFE](../../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/quality_nfe_figure/solver_quality_nfe.png)

- [新协议v2](../../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/protocol.json)、[完整统计](../../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/summary.json)、[指标CSV](../../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/profile.csv)、[配对变化CSV](../../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/paired_changes.csv)、[完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/completion.json)。
- [矢量PDF](../../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/quality_nfe_figure/solver_quality_nfe.pdf)、[图源与来源回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v2/quality_nfe_figure/receipt.json)。PNG已实际查看，标签与边界可读。

## E166：当前比较的区域误差与运动尾部

复用E149的共同180物理帧输出：Scott/Lawrence两条已开放train源片、两个固定种子、官方/E9/已拒E140三个模型；完整180帧、首30帧及后150帧全部报告。每模型完整段有720个clip×seed帧槽，GT独有360帧，种子重复使用GT；手臂PCK分母为5760个帧×关节槽，不能当独立样本数。

| 已训练模型 | 手臂局部旋转PCK(<0.5rad) | 手臂姿态RMS误差° | 手臂姿态P95误差° | 嘴/颌原系数RMSE | jawOpen RMSE | 最大相邻手臂转角° |
|---|---:|---:|---:|---:|---:|---:|
| 官方原生FOPPAS | 0.744792 | 27.016282 | 58.587128 | 0.029358 | 0.034007 | 160.427957 |
| FM E9 | 0.599826 | 39.942849 | 85.278148 | 0.064048 | 0.070696 | 37.407258 |
| E140：已拒参考 | 0.623090 | 34.450586 | 71.747275 | 0.064048 | 0.070696 | 41.731107 |

两条源片分别汇总的嘴/颌RMSE均为官方低于E9；E9与E140表情逐字节相同。全51系数的既有诊断范围`[-0.01,1.01]`越界比例：官方0、E9/E140均0.011220；严格`[0,1]`、逐通道原值范围和分母另保留，未裁剪输出，也未新增接受阈值。其余通道组包含眉、眼、颊、鼻，不等同狭义解剖上脸。

这些统计补足了正文4.2所需的旋转PCK、区域表情与尾部指标。它显示**保真误差与偶发运动跳变需要同时评价**：平均或PCK优势不足以抵消160°异常，较小最大跳角也不足以证明FM保真更好。保留E149原方向判断和E140/E151拒绝决定；双方训练预算不匹配、两个开发片已见，不能据此判断算法总体优越性、泛化、自然度或音唇同步。

- [协议](../../bvh_output/official_diffsheg/shared_speaker_quality_regions_cpu_v1/protocol.json)、[全部区域统计与分母](../../bvh_output/official_diffsheg/shared_speaker_quality_regions_cpu_v1/metrics.json)、[运行回执](../../logs/research_focus_20261011/e166_execution_v1.json)。

## 复核、执行边界与下一项

E165的15项、E166的31项合成CPU检查通过。新表再由独立四元数共轭乘法及显式差分模板核对：5190个数值比较通过，E166全部63个单例/合并/逐片汇总行已复算。检查数量不是质量样本。见[独立复算](../../logs/research_focus_20261011/independent_quality_verification_v1.json)。

E165初版入口在嵌套worker token/父PID身份检查处拒绝，尚未计算指标；[初次回执](../../logs/research_focus_20261011/e165_execution_v1.json)及[失败终态](../../bvh_output/root_motion_validation/principal_v5_temporalA/solver_quality_profile_cpu_v1/failure.json)完整保存。仅凭日志不能区分是哪一个身份条件失败。v2独立新协议与[直接CPU入口](../../logs/research_focus_20261011/run_e165_direct_cpu_v2.py)调用同一冻结分析核心，保留全部输入、公式、容差、30秒/2GiB/16MiB边界；没有修改冻结源码或旧失败。实际核心1.687秒、外层2.138秒、RSS109543424字节。E166含导出1.031秒、外层1.215秒、观察RSS83292160字节。RSS为协作观察，外层40秒仅直接进程超时，不声称Windows硬RSS或完整进程树强停证明。

原E115十项输入身份仍一致，旧71份源码中当前4份发生历史变化（trainer/dataset/base_options/runner），因此没有重跑旧生成或核验入口。新统计绑定已有输出的实际SHA及旧回执链；不把历史全部源码现态称为通过。110份E163冻结源码、9份历史、E164的11输入/7分析绑定及正文起点保持，检查点未读取或重新反序列化。

已保存[下一科学实验卡](../../logs/research_focus_20261011/next_scientific_experiment_design_v1.json)：固定E9、两条开放片/两种子、完整自身历史、25/50步、零后处理与同步计时，重复及调用量有明确设计。卡片是**设计，尚不可执行**；新源码/环境/检查点/目标设备、50步回放和资源清理仍需冻结。900秒等上限是拟议停止预算，不是已测成本，不授权GPU执行或训练。新证据本轮落在工作台，正式主比较/消融/效率空表和论文正文未改。
