# R-2026-09-25-036：UniDiffuser 模式标志异常安全修复

## 运行前冻结

E-055首次直接对整个速度场调用套非重入checkpoint时，反向重算提前退出后共享`opt.expCondition_gesture_only`残留为`pred`，下一次表情编码被错误地当成手势条件并按`[256,51]`拆分。探针内强制恢复三项模式标志才通过1/4/8/16/32步梯度配对及50步单窗资源门槛；生产`UniDiffuser.forward`仍有该状态泄漏风险。本轮只修复这个状态契约，**不把checkpoint接入训练，不改采样/损失/权重/默认推理**。

先用真实v5 E4 checkpoint、确定性合成的34帧192维输入与20帧已知前缀、Mel/HuBERT/人物ID、固定时间点在本地保存修改前普通`forward`的输出和全部参数/前缀梯度摘要（SHA-256、范数），以及直接非重入checkpoint反向后的模式状态/失败情况。随后只把`UniDiffuser.forward`改成异常安全的包装器：进入时保存`expression_only`、`expCondition_gesture_only`、`gesture_only`，原函数体搬到内部方法，使用`finally`在正常返回、异常及checkpoint提前退出时恢复进入值。保留原函数体计算顺序与参数调用，不改`__init__`结构或state_dict键。

修改后在相同硬件、随机流、输入、checkpoint上要求普通输出与全部梯度SHA-256和修改前相同、参数状态哈希不变；直接非重入checkpoint（**不使用探针外部状态恢复包装**）的输出最大差≤`1e-5`、552参数及前缀梯度相对L2差≤`1e-4`、调用后模式标志恢复原值。新增轻量回归覆盖正常返回和异常时恢复调用者原状态；现有相关回归及工作台链接检查通过。任何差异或失败即停止，不继续Adam/四窗或训练。

修改前后的记录都只作零更新本地审计；此前50步仅与原始无梯度输出一致，没有普通50步梯度等价结论，仍不放行训练。

## 结果

真实v5 E4 checkpoint哈希`7b10c93c…`、模型state_dict哈希`b99eb787…`在前后均相同。固定合成输入的普通`forward`输出SHA-256前后同为`7d186e62…`，全部552参数张量加已知前缀的梯度SHA-256前后同为`3b7e90f1…`，前缀梯度范数`0.00786582`。这比仅看容差更严格地确认该修复未改变本条件下的普通计算结果。

修改前，单次**直接**非重入checkpoint的输出与普通前向最大差0、参数/前缀梯度相对差0，但反向后`expCondition_gesture_only='pred'`残留；后续模型调用因此存在错误分支风险。修改后同样的直接checkpoint输出与全部梯度差仍0，三个标志恢复为`False/None/False`；不再依赖E-055探针的外部复位包装。权重及checkpoint哈希均不变、无优化器/验证集/训练。

代码只将原`UniDiffuser.forward`计算体移到`_forward_impl`，外层`forward`在`finally`恢复进入时三项标志；原计算顺序、参数、缓冲区及state_dict键不变。[实现](../../models/transformer.py)、[前后探针](../../assets/probe_v5_mode_flag_contract.py)、[修改前JSON](../../bvh_output/root_motion_validation/principal_v5_temporalA/mode_flag_contract_before.json)、[修改后JSON](../../bvh_output/root_motion_validation/principal_v5_temporalA/mode_flag_contract_after.json)。轻量正常返回/提前退出回归与滚动前缀/频率支持共8项通过；完整回归此前在重型`librosa`导入阶段无输出已中止，不能记为通过。

结论仅是共享模式状态的异常安全修复及单次直接checkpoint等价。**尚未把激活重算接入生产训练**；真实Adam、四窗40提交帧目标显存/梯度和质量门槛仍须分别验证，短训与长训继续阻断。
