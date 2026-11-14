# C-010 C7实际恢复及七项梯度接线已有证据；完整模型状态检查仍STOP

2026-11-07。承接[诊断v1停止和namespace v2](2026-11-07-c010-c7-real-graph-stop-and-namespace-v2.md)，本轮仅执行一次已准备的v2零更新诊断。**实际1次模型前向、1次联合VJP、0参数更新、0新动作或质量评分。** 真实恢复和七项标量接线已到达并通过对应断言，但完整state_dict哈希保持断言失败，整体仍为STOP，未自动重跑真实模型。

## 本次实际到达的检查

| 检查 | 已保存结果及边界 |
| --- | --- |
| 父点恢复 | model、parent_adam、trainable_layout、rng_after_restore四项均与既有A/B恢复摘要一致 |
| 原九项 | 九项均构造且有限，原九项总量仍记录；原总量295.14007568359375，本次七项所选标量278.1039733886719，仅是该batch的损失值 |
| 七项选择图 | 主CFM、手势速度／加速度／jerk、表情速度／加速度／jerk的中间标量adjoint均为1；top-k及语义Huber两项为None，未进入所选标量 |
| 实际参数梯度 | 同一图联合求导，梯度均有限，合计L2约1065.903284，非零；没有向参数.grad累积 |
| 优化器 | Adam状态哈希保持；step尝试、trainer.update尝试及禁止操作尝试均0 |
| 随机状态 | 图消耗随机流，诊断随后恢复，RNG摘要保持 |
| 模型整体状态 | model_unchanged=false，触发最终总断言；逐参数值摘要及逐buffer差异未保存，不能补写成通过 |

[原始worker回执](../../logs/c010_C7_real_graph_zero_update_20261107_v2/worker_result_v1.json) · [原始日志](../../logs/c010_C7_real_graph_zero_update_20261107_v2/worker_output_v1.txt) · [证据回读](../../logs/c010_C7_readonly_probe_preparation_CPU_20261107_v3/v2_evidence_readback_v1.json)。回读只核对已记录值和原恢复JSON，不重复加载模型或求导，不生成新风险／质量分数。

使用已曝光训练bank索引664–679，共16个34帧窗口；这不是完整128微批、累积、训练循环或独立未见数据验收。七项图接线正确不代表C7训练有益，也不能据此区分训练不足与总体目标不匹配。

本次worker约18.297秒，CUDA分配峰值2674840576字节、保留峰值2776629248字节，回执RSS3453194240字节；这些是该诊断的实测，不是完整训练资源承诺。[退出回执](../../logs/c010_C7_real_graph_zero_update_20261107_v2/diagnostic_exit_v1.json)记录三个身份全部退出。没有生成checkpoint，旧源文件、评分和默认推理保持。

## 状态变化的源码线索与证据缺口

本次确实使用的归档transformer在MotionTransformer的HuBERT编码器中构造BatchNorm1d(128)，并在收到pretrain_aud_feat时经过它。原配置encode_hubert=true、addHubert=true、expAddHubert=false；原恢复调用train_mode，BatchNorm因此使用训练态。训练态前向会更新running_mean、running_var和num_batches_tracked，这些是state_dict中的buffer，不需要Adam.step。

因此，**训练态HuBERT BatchNorm统计更新是有源码依据的解释**。但v2回执没有逐tensor差异，不能事后认证只有这些buffer改变，不能把参数.grad为None当参数值必然不变，也不能将整体哈希变化诊断为权重被优化器更新。当前“具体变化键”“逐参数值保持”仍为未知。这是诊断状态保护的缺口，不是FM抖动机制的新证明。

来源和配置SHA已绑定在[证据回读](../../logs/c010_C7_readonly_probe_preparation_CPU_20261107_v3/v2_evidence_readback_v1.json)；不扫描其他历史实验或重开已结束研究。

## 诊断专用保护和CPU验证

新增[ReadonlyTrainingState](../../assets/c010_c7_readonly_training_state_v1.py)，只供零更新诊断使用，**不修改生产训练**。它保留原train模式和损失／求导计算，执行前分别记录参数值摘要、buffer快照、模式及允许的BatchNorm布局，并用临时hook计数实际BatchNorm调用。

图和VJP完成后，它单独核验参数值、buffer变化名单和批次计数增量：只允许指定训练态BatchNorm的三类统计buffer变化，未知buffer或任何参数值变化仍是STOP。之后恢复buffer和原模式、移除hook，并要求完整模型state_dict恢复原摘要。参数值变化不会被buffer恢复隐藏；异常退出也尝试回滚诊断buffer，保留错误。没有改成eval模式、放宽成只看参数.grad，或把这种回滚加入实际训练。

[新CPU样例](../../assets/verify_c010_c7_readonly_training_state_cpu_v1.py)三项通过：

- 一次小型合成BatchNorm训练态前向，三类统计变化和计数+1被记录，随后完整状态恢复。
- 非允许的sentinel buffer变化仍拒绝，清理能恢复合成buffer并移除hook。
- 合成参数值变化仍拒绝，明确报告模型未恢复，不用buffer回滚伪造通过。

[CPU结果](../../logs/c010_C7_readonly_state_CPU_20261107_v1/result_v1.json)记录1次合成BatchNorm前向、0真实C7调用、0VJP、0优化器更新，CUDA未初始化。没有重跑旧梯度／恢复／评分套件；这三个小样例也不代替真实C7模型验证。

## 当前下一项

[独立准备脚本](../../assets/prepare_c010_c7_readonly_probe_v3.py)已另存[诊断v3](../../assets/verify_c010_c7_real_graph_v3.py)及[完成回执](../../logs/c010_C7_readonly_probe_preparation_CPU_20261107_v3/completion_v1.json)。保留单次16条、1前向／1VJP、零更新及原时限，仅加入诊断buffer保护、逐参数验证、清理回执和独立目录。v1、v2及全部失败／部分结果原样保留，**本轮未执行v3，也没有第二次真实尝试**。

下一项是用v3验证真实模型中的变化是否只限于允许的HuBERT统计、参数值是否保持，以及回滚后的完整状态是否恢复。此前四项恢复及七项图结果已存在，不扩样、不扫噪声、不追加研究性梯度查询。完整研究owner／握手／watchdog／STOP／清理仍未验收；此前合成IO检查的范围保持。

全部真实训练／评价／就绪门继续关闭，无训练permit、激活身份或排队动作；不追加训练，不改变原完整质量门，不重算旧30例，不自动增加D组或预算。当前没有C7质量收益、训练充分性或FM原理必然抖动的新结论，A/B收益与退化及v3稿保持。
