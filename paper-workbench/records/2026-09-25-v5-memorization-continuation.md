# R-2026-09-25-089：同设置可记忆性续训与平台检查

用户在E-090结果后明确要求“好继续推进”。本轮只回答：在同一模型、Adam、数据和目标下，继续优化是否还能降低已见片段抖动。

## 更新前冻结

- 从[E-090](2026-09-25-v5-memorization-benchmark.md)的2048步模型恢复全部参数/缓冲区和Adam一二阶矩、步计数；不新建训练起点、不重置优化器。
- 原16个train窗、GT20前缀、batch8、LR `2e-4`、FP32、梯度裁剪`.5`、正式loss权重、窗口/模型结构全部保持不变。
- 训练batch排列与随机数继续使用全局步号2049起的原公式。单步恢复检查的参数不保留，检查后再次精确恢复2048步状态。
- 累计更新上限8192（本轮最多6144次），运行上限1800秒；预留450秒用于最后配对评估、checkpoint与留出跟踪。4096/6144/8192步评估，连续两档全部已见案例达标则提前停止。时间预算不足时保留实际终点，不自动改参数或补训。
- 与E-090相同的两条链×两种子，GT历史/自身历史配对，RK4/50、零后处理，评分仅提交10帧；所有逐例质量筛线保持不变。首窗仍有GT20锚点，不验证无前缀起步。
- 18063和34000两条旧留出train链仅在最后跟踪一次；它们已在E-090被观察，不作为新的独立确认集，也不参与优化。不使用R-016/017/052正式确认链。
- 学习曲线下降/平台仅作描述性判断。通过这两个已见片段的门槛也只证明局部记忆能力，不代表全量训练、自然度、多样性或泛化已通过。

## 实现与检查

继承E-090的`batch/losses/fixed_probe/evaluate/update`原函数AST，数值函数体不改写；正式训练器方法体仍从原源码加载。本轮协议绑定56项源码与原模型/data/protocol哈希，单独保存源码快照。原实验目录保留。

5项CPU回归通过，包含Adam恢复后的下一次更新与未中断训练完全一致，以及原条件/物理指标/正式方法绑定检查。真实模型启动的模型/Adam完整哈希、原固定桥loss逐值重放、首窗RK4输出逐值重放均通过；一次丢弃更新后精确恢复2048步模型和Adam，恢复核对耗时约26.9秒。见[恢复检查原始记录](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/resume_check.json)。

## 运行状态

主训练已经结束于累计5616步（本轮新增3568步）。4096和5616步均完成全部已见配对评估；旧留出片段的零更新补充评估也已完成。**质量门槛仍未通过，出现收益放缓/波动迹象，不能继续声称只需增加原设置训练步数就能稳定改善。** 原模型及生产默认未替换，见下文预算说明。

## 已见片段结果

以下均先逐链×种子计算，再等权平均；GT历史只含前20帧。0–2048步沿用E-090证据，后续保持同一Adam及全部数值设置。

| 累计更新 | 固定桥主FM loss | 手臂姿态RMS/° | 段内手臂jerk/GT | 手臂速度/GT | 窗口内幅度/GT | 全部筛线通过 |
|---|---:|---:|---:|---:|---:|---:|
| 2048，GT历史 | 84.961 | 2.423 | 2.328 | 1.165 | 0.977 | 0/4 |
| 4096，GT历史 | 47.845 | 1.550 | 1.423 | 1.046 | 1.014 | 3/4 |
| 5616，GT历史 | 46.732 | 1.765 | 1.547 | 1.034 | 0.972 | 1/4 |
| 2048，自身历史 | 同上 | 2.517 | 2.328 | 1.163 | 0.971 | 0/4 |
| 4096，自身历史 | 同上 | 1.753 | 1.423 | 1.044 | 1.009 | 3/4 |
| 5616，自身历史 | 同上 | 2.081 | 1.554 | 1.031 | 0.963 | 1/4 |

4096步均值低于1.5，但seed27449链0为1.5084/1.5086，因此两模式均没有全部通过。5616步GT历史各例jerk为1.5209、1.5332、1.6474、1.4852；自身历史为1.5301、1.5379、1.6596、1.4883，均仅一个案例通过。其他既定姿态/速度/幅度/表情筛线均通过，失败项仍是段内手臂jerk。连续两个评估点全部通过的条件从未触发。

相对2048步，终点GT历史jerk降低约33.6%，并保留97.2%的窗口内动作幅度。**但4096→5616步八个固定案例的手臂jerk全部回升**，均值回升约8.7%；手臂姿态均值退化约13.8%。固定桥主loss仅下降约2.3%，时序jerk训练项仍下降约25.1%。因此本轮观察到“训练损失进一步下降，固定自由采样质量没有继续改善”；不能只凭loss选择训练终点。

![连续学习曲线](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/learning_curves.png)

## 接缝、手指与证据边界

- 5616步边界手臂jerk：GT历史2.468，自身历史2.890，GT为1.631。自身历史仍增加约17.1%，两模式都高于GT。边界值始终是描述项，未事后加入或改变筛线。
- 事后分组检查的手指段内jerk/GT，在GT历史下由2048步4.065降至4096步2.086，5616步回升至2.348；自身历史终点2.383。手指的原门槛只有姿态误差，不能把手臂筛线接近通过写成手指高频已解决。分组指标不影响模型选择或预设通过判定。
- 排除两模式共同首窗后的7窗敏感性结果仍保存于summary.json，最终手臂jerk比例约1.434–1.644；没有通过剔除首窗改写主要结果。
- 只有两个相互重叠的短训练片段、一个初始化和两个推理种子。结果不证明FM存在不可突破的下界，也不证明完全收敛；当前设置出现收益放缓/波动迹象，但优化噪声、学习率和训练桥目标对完整ODE输出的约束差异尚未分离。

## 预算执行与留出补全

本次每组完整采样约95秒，比E-090约49秒慢。1350.13秒时按原450秒预留规则在累计5616步停止参数更新；最终已见评估和模型保存完成后，旧留出检查触发1800秒检查，实际在下一个窗口开始时于1807.21秒停止。原STOP/异常日志保留，不能写成8192步完成或全部评估在30分钟内成功。CPU离线核验了保存模型、Adam步号5616、连续3568条更新记录、数据及56项源码绑定，生成明确标记`TIME_CAP_SEEN_SAVED`的[主运行结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/report.json)，未额外更新或采样。

在终点输出产生前已冻结[480秒、零更新的旧留出补全数值协议v1](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/tracking_completion_v1/protocol.json)。CPU最终整理首次因PyTorch 2.1的mmap只接受字符串文件名而停止，跟踪v1随后在读取尚未生成的主报告时退出，均未加载跟踪模型或执行推理；只修正文件名类型兼容性。保留[启动失败](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/tracking_completion_v1/startup_failure.json)，以[v2协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/tracking_completion_v2/protocol.json)执行，数值字段逐项相等。v2准备发生在终点已见结果之后、跟踪推理之前；没有依据终点结果更改检查模型、旧留出索引、种子或指标。此补充评估耗时单列，不能合并冒称30分钟预算内完成。

补充评估已在332.64秒（约5分33秒）内完成，零参数更新，加载的模型hash与主运行保存模型完全一致，采样前后模型状态及源码绑定均不变。主运行1807.21秒与此段332.64秒分开记录；两段执行合计约35分40秒，不含准备与离线整理。原STOP保留，不以补充评估掩盖主运行的预算截断。

| 旧留出train指标（四案例平均） | 2048步GT历史 | 5616步GT历史 | 2048步自身历史 | 5616步自身历史 |
|---|---:|---:|---:|---:|
| 手臂姿态RMS/° | 24.242 | 25.105 | 27.306 | 28.545 |
| 段内手臂jerk/GT | 6.058 | 5.151 | 5.669 | 4.176 |
| 手臂速度/GT | 2.431 | 2.235 | 2.270 | 1.934 |
| 表情系数RMSE | 0.11647 | 0.11818 | 0.14072 | 0.14013 |
| 全部筛线通过数 | 0/4 | 0/4 | 0/4 | 0/4 |

旧留出jerk平均有所降低，但姿态误差均值没有改善，仍未同时通过质量筛线；不能由减抖单项宣称泛化成功。两条链此前已观察，只作描述性跟踪，不是独立泛化确认。完整逐例结果、模型身份和零更新证据见[补充报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/tracking_completion_v2/report.json)。

## 产物与下一步

[四栏对比视频](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/seen_chain0_comparison.mp4)：同一预定链0/种子19391，GT、2048步自身历史、5616步GT历史、5616步自身历史；同音频、100帧/15FPS，无平滑/插值/限速。GT与原BVH旋转误差小于0.001°；固定根与下半身，无面部网格。已核对代表帧与全文件解码，不作为自然度盲评。

下一步优先用同一5616步模型/Adam做**固定小预算的原学习率对照与单一降低学习率候选**，保持同样的数据、更新随机流和纯输出评估，区分优化波动与目标—自由采样差异。这里仅提出下一项可区分机制的实验，未启动新学习率训练；当前证据不足以跳到500轮、继续无界加步数或判定需重构FM。

- [汇总、逐例和手指补充指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/summary.json)
- [已见4096步原始报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/seen_step4096_report.json) / [5616步报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/seen_step5616_report.json)
- [终点模型与Adam](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/final_benchmark.tar) / [CPU终点核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/finalization.json)

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/protocol.json)
- [运行状态](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/status.json)
- [源码快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/memorization_continuation_v1/source_snapshot.zip)
- [续训脚本](../../assets/continue_v5_memorization_benchmark.py) / [恢复检查](../../tests/regression/memorization_continuation_checks.py)

后续用户继续授权后，[E-092学习率配对](2026-09-25-v5-memorization-lr-pair.md)已完成：从本页5616步模型/Adam分出原LR与10倍低LR，各新增512步。低LR已见jerk降至1.085×GT且8案例过线，原LR为1.422/1.429×GT；旧留出仍未过线。因此本页的反弹不应再被单独用作架构能力下限或充分收敛的证据。
