# C-010：修复版真实连续父加载核验通过，零前向与更新

## 本次固定范围

按[上一轮接续范围](2026-10-25-c010-repeat-loader-repair-and-U32-response.md)，仅在独立受限GPU进程中连续调用两次修复版父加载器。没有重跑8项CPU套件，没有学习、原损失图、采样或质量评价。

[专用核验入口](../../assets/verify_c010_repeat_parent_GPU_v1.py)另立一次零更新范围，不借用已消费的U/W训练scope。只允许2次父加载；原显存至少9GiB、系统内存至少12GiB等启动门槛保留，owner/worker/watchdog/CPU上限收紧为120/90/105/20秒，输出8MiB、日志4MiB。Job、握手、STOP、watchdog及子进程退出机制复用已有实现，没有再运行其旧测试。

## 实际GPU结果

结果：`ACTUAL_GPU_TWO_PARENT_LOADS_PASS_ZERO_FIELDS_AD_OPTIMIZERS_UPDATES`，本次首次运行通过。

| 核验项 | 实际结果 |
|---|---|
| 父加载尝试/完成 | 2次尝试，2组完成，共4个真实E9模型对象 |
| 对象及参数存储隔离 | 四个模型对象不同，两两没有参数storage别名 |
| 第二次加载后的权重状态 | 四模型全部精确匹配原E9 model-state SHA |
| 原父模型保护 | 两组均通过原参数、buffer、模式及配置保护检查 |
| 数据包归属 | 同一个由本进程首次登记的包对象保持，不删除、不重建 |
| 中间依赖 | 两次加载之间导入真实ports、原目标桥及source adapter模块；没有进入图或加载标签银行 |
| 神经前向/AD/优化器/更新/采样/标签payload加载 | 全部0 |
| 禁止操作尝试 | 神经前向0、AD0、优化器构造0 |
| 资源 | owner约17.718秒，Job RSS峰值1880641536字节；CUDA allocated/reserved峰值2548888064/2550136832字节 |
| 清理 | Job剩余PID为空，worker、CPU reader及owner均退出，watchdog正常结束 |

worker内临时拦截 `Module._call_impl`、autograd调用、Tensor.backward及Optimizer构造；如果发生调用会先记录尝试并停止，不会实际进入这些操作。真实运行没有触发这些拦截。构造模型及装载权重不计作训练更新。

四个model-state SHA均为 `47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`。父加载器仍执行原checkpoint前后字节核验，没有复用第一组父参数或跳过第二组状态校验。

## 数据包与读回边界

本次实际加载/中间模块导入后，`datasets`包下的已登记叶集合为空；因此实际GPU证明的是根包对象安全复用及两次真实模型加载，**不是对真实非空叶集合所有变化分支的GPU验收**。非空叶对象/源码变化的拒绝分支已有上一轮CPU夹具覆盖。原九项损失closure使用单独命名空间加载归档旋转代码，不据空叶集合猜测它必须增加全局数据包叶。

独立CPU进程只读worker元数据、来源和叶文件绑定，核对准确计数、四个状态hash、对象隔离及禁止操作计数；它没有重新读取GPU模型权重或独立计算模型hash。全部实际模型状态核验由受限worker完成，不把元数据读回称为独立神经数值验证。

## 结论与下一步

**已完成的工程结论：修复版能在所测真实进程中连续加载两组独立父模型，首次真实训练遇到的“重复调用必须fresh”故障没有复现。** 不再重复双加载、旧接口或CPU套件检查。

该结论不等于完整W图、训练切换和动作捕获全部通过，也不改变已有科学停止条件：旧尝试实际U32/W0，U原操作门仅3/4来源通过。此前[真实U32有限响应](2026-10-25-c010-repeat-loader-repair-and-U32-response.md)显示修正仍偏均值，不能只因加载器修好就补跑W、提升旧U终点或放行质量。

学习/质量v2模板仍关闭，未创建新学习scope，没有重训或排队。下一项工作应针对已有真实U32干预偏弱，明确一个有依据的新有限双组方案及其可解释停止条件；不直接加步、调LR、降低门槛或重用已消费scope。只有新的真实完整学习与自身历史质量比较，才能更新减抖、保幅度和保姿态的实证判断。

## 证据

- [本次零更新协议](../../logs/c010_repeat_parent_GPU_real_20261025T091909Z/enabled_probe_protocol_v1.json)
- [真实worker](../../logs/c010_repeat_parent_GPU_real_20261025T091909Z/actual_run/worker_result_v1.json)
- [CPU元数据读回](../../logs/c010_repeat_parent_GPU_real_20261025T091909Z/actual_run/CPU_readback_v1.json)
- [完成收据](../../logs/c010_repeat_parent_GPU_real_20261025T091909Z/actual_run/completion_v1.json)、[原生命周期](../../logs/c010_repeat_parent_GPU_real_20261025T091909Z/actual_run/lifecycle_v1.json)
- [最终交接](../../logs/c010_repeat_parent_GPU_real_20261025T091909Z/final_handoff_v1.json)
