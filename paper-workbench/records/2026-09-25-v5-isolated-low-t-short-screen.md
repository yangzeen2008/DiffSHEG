# R-2026-09-25-008：低学习率手势隔离下的低时间点补偿短筛

## 预注册条件

先完成 [E-029 无更新梯度审计](2026-09-25-v5-candidate-low-t-gradient-audit.md)，确认粉色 E-024b 候选在 `t=.02` 的手势时序组梯度仅为主预测梯度的0.0525%。E-023 曾在高 LR/全模型路径中试过同型时间补偿并失败，因此本次只检查：在已经较稳定的 E-024b **低 LR、仅手势分支**条件下，它能否产生足够的纯模型闭环收益。

E-030 与 E-024b 固定相同原 E4 权重、Adam755、512个训练目标、64次更新、batch8、LR2e-5、`encoder_ges` 才更新、四链×两种子、20+10+4、RK4/50、零后处理；唯一训练机制差异是对手势速度/加速度/jerk 三项逐样本乘 `w(t)=(.5/max(t,.1))²`，范围 `[.25,25]`。主速度场、x0、top-k tail、表情及共享分支不变。全部64步训练条件和随机流哈希与 E-024b 一致；首步未指定的损失逐值一致，非手势权重/buffer 与源 E4 逐值相同，推理表情与 E4 逐值相同。

预定放行须同时满足：相对 E-024b 手臂 jerk 至少下降5%、旋转 MSE 不升、速度不低于 E-024b 的95%且不超过GT的1.2倍、表情逐值相同。否则不保存候选权重，不做100窗口或更长训练。

## 短筛结果

| 四链双种子、后五窗提交区 | E-024b 粉色参照 | E-030 低`t`补偿 | 变化 |
|---|---:|---:|---:|
| 旋转 MSE (rad²) | 0.14157049 | **0.14135549** | −0.152% |
| 手臂段内 jerk RMS | 5.993418 | **5.831746** | −2.697% |
| jerk / GT | 2.163 | 2.104 | 仍约2.1×GT |
| 手势速度 / GT | 1.062609 | 1.048717 | −1.307% |
| 手臂窗内幅度 RMS | 11.681° | 11.620° | −0.526% |
| 嘴/下颌、全表情 MSE | 0.00570493 / 0.01533845 | 相同 | 逐值相同 |

8组配对 jerk **8/8下降**，旋转误差6/8下降；速度8/8下降。改动有小幅一致作用，但 jerk 平均仅−2.7%，**未达到预注册的−5%门槛**，且幅度略收缩。联合门槛失败；脚本记录 `screen_candidate_weights_saved=false`，候选权重文件不存在。只有短筛输出、日志和诊断报告，没有新生产 checkpoint，也没有启动100窗口、五轮、20或500轮。

## 结论边界

低`t`时序梯度弱化是真实训练机制，时间补偿也确实略减闭环高频；但它**不能单独解决用户看到的明显抖动**。不能因8/8方向一致就越过事先质量门槛，也不能持续放大同类损失来追逐微小指标。E-027/028 显示自由 ODE 中途临时估计与终点不一致；下一步更适合检查轨迹/端点一致性或模型结构，而不是直接扩大现有时间权重。任何新机制仍须先无更新数值审计和同起点有界短筛，再按 smoke→pilot→同100窗口纯输出与视觉复核放行。

证据：[协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_t_screen/protocol.json)、[逐步训练日志](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_t_screen/training.jsonl)、[双种子配对报告与门槛](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_t_screen/report.json)、[幅度/关节拆分](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_only_low_t_screen/motion_analysis.json)、[执行脚本](../../assets/probe_v5_adam_state.py)。
