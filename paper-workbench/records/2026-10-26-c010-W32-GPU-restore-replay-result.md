# C-010：真实GPU的W32恢复与初始重放通过，0更新

接续[W544独立自动评价实现](2026-10-26-c010-W544-independent-quality-runtime.md)，按已命名的下一步完成一次有界、零更新的真实GPU恢复与初始W32重放。**32次实际候选场、四组固定监测、288个观测数组精确复现；VJP、优化器step和参数更新均0。**没有启动512步续跑或W544质量生成。

## 本次真实范围

新增[独立诊断协议](../../utils/c010_W32_restore_probe_v1.py)、[只读恢复包装器](../../utils/c010_W32_restore_probe_state_v1.py)和[自有进程入口](../../assets/run_c010_W32_restore_probe_v1.py)。只接受原自身W32参数、完整Adam两组矩/step32、原实际学习率及原C32/几何/E9谱系。恢复使用与W32Adam相同的VAdam构造和参数/矩装载逻辑；禁止更新ticket、apply、训练快照发布，并拦截实际Adam.step和AD入口。

本次实例化**1个只读用途的真实Adam对象**并装载其原step32状态，没有调用step，不是“优化器实例0”。训练协议/准入函数没有被替换、临时启用或伪造训练scope；该诊断不等于完整训练入口已运行。

调用现有RealPorts的初始monitor图/观测主体，跳过其训练initialize、控制器、梯度和更新路径。只运行原四来源各8次候选场，沿相同种子、GT上下文、HuBERT、语义权重和九项原目标计算；原训练桥接不生成独立参考RK4轨迹。本轮没有测试推理历史路径或W544完整输出。

重放需要读取既有训练bank中16个选定窗口及4份已经开放的训练标签，以恢复原motion/sem和join。**开发集标签读取0、封存标签读取0**，不能把这次写成“所有标签读取0”。没有新目标样本或支撑集选择。

默认诊断协议关闭。按本次“继续推进”及前述命名零更新步骤，另建单次诊断scope，字段固定32/VJP0/更新0；仅本次启用协议开启两个诊断执行标志，training_authorized与parameter_updates_permitted始终false。原9GiB空闲显存/12GiB主机内存门、allocated6GiB/reserved8GiB、Job RSS8GiB保持；共享600秒（含独立CPU60秒）、watchdog630秒/owner660秒，不自动重试或延长。启动准备显存9324MiB，未降低资源门。

## 实测与独立读回

实际运行：[20261025T162356Z](../../logs/c010_W32_restore_probe_real_20261025T162356Z/actual_run/completion_v1.json)，北京时间2026-10-26。一次启动完成，没有GPU失败或重试。

| 项目 | 结果 |
|---|---|
| 实际候选场 | 32；四来源monitor全部完成，原九项及total的四组均值逐值精确相等 |
| 观察数组 | 32组×9=288个：hidden、mask、xt、time、prefix、pred、base、DC、AC，形状/类型/内容与原实际W32逐项精确相等 |
| 参数/Adam状态 | GPU恢复后CPU往返摘要与自身原W32完全相同；32场后参数、完整矩、step32、C32/adapter固定状态无变化 |
| 父模型 | 两份实际E9状态hash复核一致，无grad缓冲写入；监测hook/session已移除 |
| 梯度与更新 | 实际VJP0、AD尝试0、step尝试0、参数更新0；只读恢复Adam实例1 |
| 标签 | 已开放训练标签4，选定训练窗口16；开发集0、封存0 |
| 资源时间 | owner30.578秒，worker记录距owner起点26.172秒 |
| 峰值 | GPU allocated1.228GiB/reserved1.248GiB，Job RSS1.748GiB |
| 收尾 | worker与CPU reader均退出0；Job无剩余PID，最终查询原Job已不存在，完成文件及源绑定复核一致 |

[CPU独立读回](../../logs/c010_W32_restore_probe_real_20261025T162356Z/actual_run/CPU_readback_v1.json)重新装载原小W32容器和新诊断状态，核验参数及全部Adam树摘要、288数组与四组monitor；没有再次运行父模型。[最终交接](../../logs/c010_W32_restore_probe_real_20261025T162356Z/final_handoff_v1.json)绑定完成链、真实输出、CPU证据及仍关闭的训练/质量模板。

启动前只做了[6项新增保护检查](../../logs/c010_W32_restore_probe_CPU_20261026/new_guards_v1.json)，没有重跑旧CPU、梯度、接口、C32或质量套件。收尾元数据检查首次把“Job不存在”的ValueError误当OSError处理而结束；随后按该工具的确切错误“Cannot create/open owned job: 2”确认ERROR_FILE_NOT_FOUND，仅修正检查调用，没有重跑GPU或改动实际完成记录。

## 结论与停止边界

这次排除了**该独立诊断路径中的W32参数/矩恢复错误和初始桥接观测漂移**：恢复后确实回到原W32数值状态。不能扩展成已验收训练入口、第一次续跑更新、完整推理历史、W544质量或FM抖动根因。

真实质量结论仍是已有W32的REGRESSION_STOP；本次没有质量改善，也不能区分训练不足与目标不匹配。后续判别仍依赖既定“同目标/同学习率/同容量、从自身W32连续新增512到544，再独立16例评价”的实际干预；它不是本次零更新诊断的自动下一阶段。

当前免训练实现和GPU恢复重放已收束。**原训练模板继续关闭，W544评价模板继续关闭且未绑定真实端点，没有训练scope或排队动作。**维持暂不追加训练，停止在训练边界，不再用同类接口/恢复检查替代缺失的实际干预。
