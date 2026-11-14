# C-010 固定九项／四项配对：本次在主存准入阶段停止

日期：2026-11-03。结果：**STOP_NO_AUTOMATIC_RETRY — Admission host memory**。

本次在明确列出“现在开始固定九项／四项配对训练、两臂各755次更新、总时限120分钟”的直接问题之后，收到用户“继续推进”，按对该具体问题的肯定回复执行一次命名尝试。该解释及原问题／回复逐字保存在[授权语境记录](../../logs/c010_auxiliary_pair_launch_20261103_single_v1/authorization_context_v1.json)，没有把用户回复伪记为字面说过“开始”。授权只用于本次固定方案，不自动重试、恢复、加时或扩步。

**没有发生训练。** 唯一 owner 启动后，在创建研究根目录之前即因可用主存不足 16 GiB 被拒绝；研究 worker 未启动，IO 未安装，模型／前向／loss／反向/VJP／更新／采样／评分及研究载荷读取均为 0。没有 smoke 或旧测试重跑。

## 实际运行与停止位置

- [外层监督回执](../../logs/c010_auxiliary_pair_launch_20261103_single_v1/supervisor_result_v1.json)：实际 owner 启动 **1 次**，约 **0.438 秒**结束，owner 返回码 1，cleanup_errors 为空。
- [owner 原输出](../../logs/c010_auxiliary_pair_launch_20261103_single_v1/owner_console_v1.txt)：失败位于命名控制源的 `available >= 16*GiB` 检查，精确原因为 `RuntimeError: Admission host memory`。
- 该检查在磁盘／GPU 准入、创建研究根、进程令牌文件、启动研究 worker、安装 IO 或读取模型之前。`logs/c010_auxiliary_pair_real_20261103_single_v1` 未创建；没有 events 或 checkpoint，不将“无训练事件”冒充完成了零更新模型验收。
- 三个创建时间绑定的所属 PID 22756、14384、16168 均已退出；原 supervisor 身份也已退出，清理没有触碰其它进程。

这是一次资源准入 STOP，不能用于评价 A/B、损失目标、梯度、动作质量或训练充分性，也没有触发新执行器的真实数值阶段。

## 停止后的独立资源观察

[只读快照](../../logs/c010_auxiliary_pair_launch_20261103_single_v1/post_stop_resource_snapshot_v1.json)是**停止后的另一个时间点**，不是原准入检查的精确读数；原失败点只保存了“不足16 GiB”的条件事实。

| 项目 | 停止后观察 | 原准入要求 | 此时缺口 |
|---|---:|---:|---:|
| 可用主存 | 约14.036 GiB | 至少16 GiB | 约1.964 GiB |
| 空闲显存 | 9842 MiB，约9.611 GiB | 至少10240 MiB | 398 MiB |
| GPU总量／已用 | 12282／2156 MiB | 仅观察 | 不是本次训练占用 |

原尝试只执行到主存检查，**没有在原尝试中触发 GPU 准入失败**；停止后快照说明当前显存余量也低于建议门槛，不能把它倒写为原停止原因。

快照中两个 git.exe 和一个 python.exe 分别约1.1–1.25 GiB RSS，另有其它应用占用；这些身份未绑定为本次所属进程，没有关闭或修改它们。RSS 不能直接相加当作可释放系统主存，也没有据此断定某个进程是唯一原因。没有改变内存／显存门槛或系统设置。

## 来源、一次性控制与保留

旧 v1/v2 禁用源码及规格保持；本次另建命名控制层、连接层和监督入口。连接层相对 v2 只改变文档及控制源引用；控制层相对 v2 只开启本次专用开关、限定命名根／activation ID 并引用对应连接层，数值 AST 保持。三源码静态编译及 **244 项**旧源码／证据绑定核对通过后，才启动唯一尝试。

- [启动前源码读回](../../logs/c010_auxiliary_pair_launch_20261103_single_v1/source_admission_readback_v1.json)
- [本次计划](../../logs/c010_auxiliary_pair_launch_20261103_single_v1/active_plan_v1.json)及[单次许可](../../logs/c010_auxiliary_pair_launch_20261103_single_v1/single_attempt_permit_v1.json)
- [唯一启动 claim](../../logs/c010_auxiliary_pair_launch_20261103_single_v1/exclusive_launch_claim_v1.json)
- [已消费状态](../../logs/c010_auxiliary_pair_launch_20261103_single_v1/activation_consumption_v1.json)

启动时保存的 active_plan 是历史授权输入，不覆盖成“未启动”或伪造为成功。claim 已消费，正式 start 入口拒绝重复 claim，owner 入口还要求原活 supervisor 祖先身份；原 supervisor 已退出。命名激活源码保留为失败证据，不作为默认推理或通用启动器，不重用本次许可。旧默认禁用版本继续保持关闭。

## 当前决定

本次单次尝试已结束，0 参数更新，没有后台训练、重试、恢复、扩步或队列。原数值预算、质量门、旧分数及论文稿保持。停止后的资源读数不构成未来准入保证，资源余量需要先恢复，未来启动时仍按原门槛重新判断。

没有再开接口／假进程／模型准备支线；资源不足不改写为 FM、训练目标或新执行器数值错误。本次许可不自动排队等待资源，也不因尚未训练而自动重试。没有当前需要执行的研究任务。
