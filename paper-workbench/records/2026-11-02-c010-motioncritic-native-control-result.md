# C-010：MotionCritic原生对照实测完成，不能单独保证减抖与幅度保留

承接[独立质量信号筛查](2026-11-02-c010-independent-quality-signal-screen.md)。本轮实际运行冻结预训练MotionCritic，而非再做接口检查：使用作者公开的4条原生SMPL示例，每条固定原件加6个对照，共28条评分。**本组不能支持把该分数作为本项目减抖、幅度保真或R位置信任的单独判据。** 这不是对其整体方法无效的证明。

没有训练、优化器、AD或参数更新，没有读取DiffSHEG标签/封存输出或生成新的DiffSHEG动作；新增的是24条公共原生干预对照，另有4条原件。旧评分、STOP与默认推理保持。

## 来源、时间与固定对照

采用[作者官方发布](https://github.com/ou524u/MotionCritic/tree/71e9f52e67df4d9924607afd6ac4e0d4dc0dd27e)，只读取`critic.py`、`drop.py`、`rotation_conversions.py`和`parsedata.py`；逐文件Git blob核对通过，没有运行其下载/安装/训练脚本。使用README链接的`visexample.pth`全部4条原件，顺序不变；不是按得分挑选的4条GT。

权重来自作者链接的[Hugging Face发布](https://huggingface.co/littlekoyo/MotionCritic/tree/e3a2be31f4b6813bc03835bd0aa66e6bb6030dd7)，273673513字节，SHA256为`b846f9adf61b8cc2cae84e567add0a086223b5a9ea3c483746216ebcdf43e668`。权重/示例仅以`torch.load(..., weights_only=True, map_location='cpu')`读取，没有不安全加载回退或新增allowlist。

原件均60帧、24个旋转槽加根位置；不重采样、不重定向BEAT、不补造腿部动作，也不读取SMPL网格。示例文件没有经本轮认证的FPS，动态量以帧索引计算，**不将其称为15/24Hz物理jerk**。相同公式在FP64执行旋转预处理，再将评判器输入转为FP32；与作者FP32演示并非逐字节相同的预处理复现。

各例固定以下操作，全部在任何评分前完成：

- 原件不改。
- 旋转槽16–21的内部相邻帧交换，首尾不换；保留每关节完整姿态集合和全段pairwise幅度。
- 同槽右乘交替±0.1rad的X轴旋转。
- 同槽相对首帧的SO(3)测地偏移减半。
- 同槽固定为首帧（手臂静止对照）。
- 所有旋转及根位置固定为首帧（全静止对照）。
- 同槽左乘恒定0.5rad的X轴旋转；保留pairwise幅度及局部body-frame动态。这是姿态偏移敏感性对照，**不是已认证的解剖损伤**。

其余旋转及根位置在手臂操作中数值保持。独立四元数读回保存FP32动作，核对56个幅度/动态标量、8个距离集合保持案例及24个保护案例；帧交换需比较距离集合，不能要求原帧索引下的距离矩阵逐项相同。

## 实际评分响应

数值为对原件的critic分数增量，正值表示评判器更偏好对照。四列顺序为原公开示例0–3，不能当作独立抽样置信度或人类偏好准确率。

| 对照 | 得分增加/降低的例数 | 四例分数增量 |
|---|---:|---|
| 时间打乱，幅度保持 | 1 / 3 | −0.25735，−0.10039，+0.14539，−0.05994 |
| 交替抖动 | 2 / 2 | +0.01883，+0.11678，−0.23242，−0.23029 |
| 半幅 | 2 / 2 | +5.08491，+1.53333，−0.58154，−6.45175 |
| 手臂静止 | 2 / 2 | +4.34655，+1.52749，−0.97958，−8.04425 |
| 全静止 | 2 / 2 | +3.09975，+1.59976，−0.29931，−8.41341 |
| 恒定姿态偏移 | 1 / 3 | +1.44400，−0.48452，−0.93302，−6.08362 |

四例时间打乱的局部jerk均增加至原来的1.72–21.68倍，同时全段幅度保持；示例2的jerk为21.68倍但分数仍增加0.14539。四例交替抖动的jerk均增加至1.27–34.80倍，其中2例分数增加。交替扰动还使幅度增加约0.94%–2.89%，并非只改变唯一时序因素。

半幅操作的实测pairwise幅度为原来的50.08%–50.80%；手臂/全静止的手臂幅度和jerk接近零。它们均有2例比分数原件更高，说明**当前分数不能独立保证保留动作活动**。

原件的感知质量没有被本轮独立认证，静止也可能比一个原本很差的动作更自然。因此不能把上述计数称为“MotionCritic错判2/4”，不能宣称静止一定错误、已发现奖励攻击或验证了BEAT迁移。可以确认的更窄事实是：本固定干预组的得分不随新增局部jerk一致下降，也不普遍拒绝活动缩水；原定单分数保护用途没有得到支持。

## 执行失败与修正全部保留

本轮新验证脚本发生过实现错误，未以错误结果作质量结论：

1. [初次CPU范围](../../logs/c010_motioncritic_native_controls_CPU_20261102/generation_failure_v1.json)在原FP32旋转往返精度检查停止，0模型评分；最大矩阵差0.000346。另立[同公式FP64构造](../../logs/c010_motioncritic_native_controls_FP64_CPU_20261102/generation_result_v1.json)，保留原1e-5要求及全部对照参数，28条构造通过。
2. 独立核对初稿误将帧置换的距离集合保持写成原索引矩阵保持；调用编排又未正确拦住后续入口。随后DataParallel自动选GPU，CPU状态hash处停止，0评分。[该失败](../../logs/c010_motioncritic_native_controls_FP64_CPU_20261102/scoring_failure_v1.json)保留。改为显式CPU并修正距离集合核对后，物理审计先通过；[CPU运行](../../logs/c010_motioncritic_explicit_CPU_response_20261102/failure_v1.json)实际完成5次forward，在120秒上限停止，没有发布整组分数。
3. 改为明确限额GPU推理。首次GPU已完成28次forward，但进程内清理错误地要求CUDA分配为0，阻断结果保存，[失败保留](../../logs/c010_motioncritic_native_GPU_response_20261102/failure_v1.json)。最后一份独立范围先保存全部分数，再记录清理状态并以进程退出核对资源释放；没有改输入、权重、前向数学或按分数选对照。

**累计实际forward为61次：未发布CPU5次＋未发布GPU28次＋最终完整GPU28次。** 两次评分前停止另计为0次forward。旧GPU计划中“partial calls not scored”的措辞应更正为“已计算但未发布/未用于选择”，不能读成CPU调用为0。

最终完整面板约3.063秒，GPU峰值分配约139MiB、预留160MiB，未超过1GiB限额；主机采样RSS约981MiB。权重前后状态SHA一致，全部参数不求导，梯度为空，更新0。退出前仍有32MiB进程内分配，未伪称已清零；外部核对所有本轮worker进程已退出。GPU总使用量包含桌面应用，不用设备总显存差冒充本任务精确释放量。

## 当前决定

停止把这个固定MotionCritic分数扩成R位置开关、幅度保护老师或动作优化reward；不追加种子、扰动幅度或BEAT适配来寻找通过。其作为其他感知方面的辅助观察价值仍可能存在，但本轮没有证明这种价值在本项目有效。

下一方法仍须提供条件相关的运动保留依据，并同时保留原姿态、幅度、段内/接缝动态及世界手部评价。**本次完成的是评判器能力边界实验，不是新的抖动修复，也未建立可直接执行的下一修复。** 暂不追加训练，无候选或后续实验队列。

工件：[冻结对照计划](../../logs/c010_motioncritic_native_controls_CPU_20261102/plan_v1.json)、[保存对照](../../logs/c010_motioncritic_native_controls_FP64_CPU_20261102/native_controls_v1.npz)、[最终GPU范围](../../logs/c010_motioncritic_native_GPU_response_closure_20261102/plan_v1.json)、[28条完整分数](../../logs/c010_motioncritic_native_GPU_response_closure_20261102/result_v1.json)、[独立读回](../../logs/c010_motioncritic_native_GPU_response_closure_20261102/independent_readback_v1.json)、[最终交接](../../logs/c010_motioncritic_native_GPU_response_closure_20261102/final_handoff_v1.json)。独立[读回脚本](../../assets/audit_c010_motioncritic_native_responses_v1.py)检查28个配对分差、7组计数、28条物理关联及进程退出，不新增模型调用。原公开权重/代码保留在独立日志目录，没有安装依赖或修改默认环境。
