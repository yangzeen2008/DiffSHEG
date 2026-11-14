# C-010：v3已恢复A并完成一次前向，整体状态不变断言STOP

本轮将[已核对的缓存/IO bootstrap](2026-11-02-c010-owned-dependency-bootstrap-cpu.md)连接到[v3独立入口](../../assets/c010_auxiliary_bundle_zero_acceptance_v3.py)，静态确认原one_arm、ZeroOnlyBackend隔离类、输入及全部数值限额与v2一致，然后执行**一次**原固定零更新owner。

**已实际恢复A_nine父点并完成1次真实前向和1次损失计算，0反向/VJP/优化器更新/采样/评分/checkpoint写入。** 随后整体encoder.state_dict摘要与前向前不同而STOP；B未构造或恢复，配对验收未完成。没有重试或追加前向。

## 已经成立的运行证据

[A恢复收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v3/A_nine/parent_restoration.json)由原真实恢复helper写入，核对了原E9模型、完整Adam1510及原moments，参数布局与FP32范围，且只调整两臂预定公共LR。其模型摘要为47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5；原Adam摘要为a085aef7d5964e55a63adbe70a016fe99796b411f457c75fb373b8abb4231799。

[失败栈](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v3/worker_output_v1.txt)位于one_arm中原forward、loss计算及CUDA同步之后的整体状态比较。根据绑定代码执行顺序，A的RNG保存—扰动—恢复往返检查已经越过，原九项FP32/live/有限及原总值顺序检查已经越过，A选择返回原总对象；但这些局部观察没有在失败前逐项持久化，不能补造实际loss数值或RNG前后摘要。

## 本次真正失败的条件

RuntimeError: Model state mutated without update。

state_dict同时包含可学习参数和运行缓冲区；原验收把“无参数更新”误写成“整个状态不变”，与原train模式的BatchNorm路径不兼容。只读源码核对发现：

- 原固定配置encode_hubert=True、addHubert=True，且未开启expression-only条件分支。
- 原MotionTransformer.hubert_encoder含nn.BatchNorm1d(128)，对传入pretrain_aud_feat实际走HuBERT编码路径；UniDiffuser含expression与gesture两个MotionTransformer。
- 原train_mode调用encoder.train()；本机PyTorch BatchNorm在training且track_running_stats时递增num_batches_tracked并更新running_mean/running_var。它们是state_dict中的缓冲区，不是optimizer.step产生的权重更新。

因此BN运行统计是有直接源码依据的变更候选，也足以说明原整体状态不变判据不适用。**本次没有保存逐键前后差异，尚不能证明只有BN缓冲区变化，也不能证明任何具体参数真的变化。** 静态候选为encoder_exp/encoder_ges下hubert_encoder.1的三项运行统计；候选名称不是实际差异清单。

整体摘要检查先失败，之后的Adam前后摘要、全部grad缓冲为空及最终配对检查没有执行完成；不能把0次step偷换成这些独立检查已经通过。B无恢复收据，两支原九项值相等和B四项选择仍未实测。

## 实际计数与清理

| 项目 | 本轮v3实际 |
|---|---:|
| owner / worker启动 | 各1次 |
| 恢复父模型分支 | A_nine一支 |
| 模型根前向 / loss图 | 1 / 1 |
| backward / VJP / optimizer.step | 全0 |
| 采样、评分、checkpoint写入 | 全0 |
| IO边界拒绝事件 | 0 |
| 自动重试 / CPU完整导入检查重跑 / 旧套件重跑 | 全0 |

本轮允许并实际打开父checkpoint、已开放条件/标签包及四份train统计数组，共7个选定载荷路径。不能沿用v1/v2的“载荷未读取”说法。没有读取封存输出或其它模型；输出目录未生成模型/动作NPY/NPZ/TAR/PT/PTH文件，未保存这次活模型的任何变化。

[worker收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v3/worker_result_v1.json)约29.391秒；[owner收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v3/owner_result_v1.json)约31.344秒。26344、28668、3544三个原创建时间绑定的进程均已退出；随后GPU已用1101 MiB、空闲10897 MiB，回到约1.1 GiB背景占用。未记录精确RSS/CUDA峰值，不补造。

53份归档源码hash、v1/v2失败及全部旧入口、真实后端、禁用训练规格和冻结资料保持。v3原输出、A恢复收据、STOP_REQUESTED及新入口hash保存不变；真实训练run仍关闭，无后台队列。[本轮交接](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v3/final_handoff_v1.json)。

## 下一范围

下一非训练项只修正零更新验收的状态观察：按named_parameters、optimizer和named_buffers分别逐键记录，严格要求参数/Adam不变；审计BN计数与运行统计、其余缓冲不变，并在记录后恢复临时缓冲快照。原train模式、GT桥、dropout和固定输入不得为了通过而切换eval或关闭BN。

先实现并审阅记录/判据修订，本轮不再次前向、不直接改断言重跑v3。任何后续有界验收仍需独立新目录和原限额，不能把v3改写成PASS或把BN候选当成实际差异。此结果是恢复/验收语义问题，不证明FM抖动原理、训练不足、目标不匹配或任何质量收益；联合质量决策层与训练准入仍未完成。
