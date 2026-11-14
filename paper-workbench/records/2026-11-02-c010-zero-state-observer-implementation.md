# C-010：零更新状态分项记录已实现，尚未运行验收

本轮按[v3停止后的范围](2026-11-02-c010-auxiliary-bundle-zero-acceptance-v3-stop.md)只实现和静态审阅。新增[状态记录器](../../assets/c010_zero_state_observer_v1.py)及[独立v4入口](../../assets/c010_auxiliary_bundle_zero_acceptance_v4.py)，只执行v4 prepare，没有启动owner/worker或再次前向。v3的失败、STOP、源码和原收据逐字节保留。

## 已实现的判据

1. 在原固定前向之前，将named_parameters、完整Adam state_dict的类型化逐键摘要、named_buffers、模块train标记及BN配置写入state_before_v1.json。参数/Adam只保存形状、类型和精确字节摘要，不复制或保存其完整数值；仅运行缓冲区在进程内保留CPU快照以回滚。
2. 原forward和原backward_G损失计算后，先写state_after_v1.json，再判断不变性。参数与Adam（含参数组配置）必须逐键完全不变，参数对象/状态布局不变，梯度缓冲必须为空，Adam步数仍1510。任何一组变化都STOP；不会因为先发现参数变化而丢掉已经采集的Adam差异。
3. 只允许源码确认的encoder_exp/encoder_ges下hubert_encoder.1两处BatchNorm1d运行均值、方差、计数进入单独审计。要求原train和track_running_stats、配置/形状/dtype/device保持，计数增量等于实际模块调用次数且调用次数至少1，统计有限、方差非负。其它缓冲必须逐字节不变；新增/消失缓冲或额外BN均STOP。**不重算BN统计递推，也不把此检查当统计正确性或动作质量证明。**
4. 无论前向、loss或检查是否失败，都在finally尝试恢复全部临时缓冲，核对精确字节，并写buffer_rollback_v1.json与state_observation_v1.json。回滚失败即STOP；之后清理trainer。参数/Adam异常不会被“修好后通过”，不保存其checkpoint，由独立worker退出释放。超时/被终止时仍以owner限额为准，不能保证来得及完成回滚或落盘。
5. RNG往返结果、前后随机流、选择器九项值以及已完成分支各有局部JSON；终止收据列出已有局部文件。失败后能保留已完成证据，不补造未完成项目。

## 本轮验证与边界

[准备计划](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102_v4/plan_v1.json)及[静态回读](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102_v4/revision_readback_v1.json)已生成。两份新源码编译通过；原t.forward和t.backward_G调用AST、ZeroOnlyBackend隔离类，以及owner除新增observer源码绑定外均保持。原输入、train/GT桥/dropout、两臂次序和数值限额未变，未切eval或关闭BN。完整训练后端仍禁用，原训练规格未变。

只执行prepare：未导入Torch/NumPy/归档模型，0模型构造/前向/loss/反向/VJP/更新/采样/评分/研究载荷读取。真实v4输出目录未创建，旧12/9套件、CPU完整导入检查和旧真实验收均未重跑，无新增合成运行。静态审阅不是记录器的动态测试；**逐键摘要、BN计数和异常回滚尚待真实运行验证**，也没有据此认定v3仅BN变化。

## 下一唯一执行项

在独立v4新目录做一次原范围零更新验收：同E9/Adam1510和已开放index0，两臂各最多1次根前向及loss图，共最多2次；owner180秒含清理、worker150秒，原主存/GPU上限不变。禁止反向/VJP、step、采样、评分、checkpoint和封存输出，失败保留STOP、不自动重试。只有状态分项审计及配对检查实际通过，才能报告此恢复/接线验收完成；不据此宣布质量改善、训练准入，或区分训练不足与目标不匹配。本轮不执行此项，无后台队列。
