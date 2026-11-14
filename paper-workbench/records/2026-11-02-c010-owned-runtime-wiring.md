# C-010 默认关闭的 owner/worker 接线骨架

日期：2026-11-02。状态：**OWNED_RUNTIME_SOURCE_STATIC_ONLY_NOT_RUNTIME_VALIDATED**。

本次完成上一入口指定的源码与元数据工作：连接新产物 IO、进程身份、阶段与调用预算、stdout、停止及清理。没有启动研究 owner/worker，没有安装审计策略，没有打开研究载荷，也没有模型、前向、反向/VJP、更新、采样或评分。没有新合成运行或旧套件重跑。

这不是训练准入，也没有增加“抖动得到改善”或“训练不足／目标失配已区分”的证据。原抖动、幅度及姿态质量问题仍未解决。

## 本次实现

- [控制层](../../assets/c010_owned_runtime_control_v1.py)：模块与 owner/child 首句均关闭；owner 先核对新方案及单次许可，才可能检查资源、创建专属新根和进程。代码包含 nonce、真实 Python PID／create-time／祖先关系握手，兼容 Windows venv 启动器。没有 owner CLI、启动命令、许可生成器或队列。
- [阶段连接层](../../assets/c010_owned_backend_v1.py)：worker 先安装受控 IO／缓存路由，再导入 NumPy、Torch 和归档模型。继承原恢复、训练循环、损失选择、累积／裁剪、随机流及 RK4/50 生成实现；改接有界 JSON／事件 writer、原子 checkpoint 事务和生成后的标签解锁。十份 checkpoint 的原 serializer 参数及 RNG 载荷 AST 保持；新 receipt 显式补充 epoch，满足既有固定风险端点核对。
- CPU 物理评分和 JSON 判据仍复用原 producer／consumer，改由独立 CPU 子进程执行同一身份／早期 IO 握手。stdout 改用有界管道泵；先取得有界日志槽位再创建子进程。30 次评分及后续判据共用一个 900 秒截止时间，不续时。
- 控制层包含独立进程树 RSS／主存／显存余量监测、周期目录盘点、STOP、按 create-time 匹配的所属进程清理，以及失败／清理回执。清理有独立截止时间；活动预算到期不能阻止进入清理。SETUP 从 owner 发出 grant 的时刻计时，覆盖 worker 的 IO 和依赖导入，不能等导入完成后重新开始 180 秒。

原只读策略、新产物 IO v1、原后端、原固定风险适配器及所有旧规格均未修改。新 `RuntimeIO` 仅在新入口中补充两项连接规则：既有受限 cache/temp 例外可供评分依赖使用；owner 的两个既有终止控制槽位预留各 1 MiB，允许在配额 STOP 后尝试发布失败信息。它们没有放开研究文件路径或角色，也不保证磁盘已满时一定能写入。

## 固定风险的独立准入桥

原适配器 `run` 首句依赖旧 `LIVE_BACKEND_ENABLED=False`，不能直接复用该关闭入口。新连接层只在新 owner 门和 `stage_bridge_enabled` 同时通过后，从已绑定原源码提取同一 `run`，将**第一条准入语句**替换为新 owner／IO／全30回执检查；第一条之后的全部 AST 节点保持一致。旧全局开关和旧禁用定义不修改，禁用定义只作冻结数值声明。

新门本身也默认关闭，当前没有编译执行这个桥、调用风险适配器或构造模型。静态 AST 保持不能代替真实数值一致性、风险分片或 RNG 清理验收。

## 预算连接与限制

沿用原禁用协议的建议：owner 总 7200 秒；worker 活动 6780 秒及清理 120 秒；八阶段上限依次为 180／1200／1200／2400／600／120／900／180 秒。阶段只前进，同阶段调用不更新绝对截止时间。

调用上限连接为训练 3010、生成 24000、固定风险 768，整体 27778 根前向；两臂合计 1510 次 optimizer 尝试／完成，最终要求精确计数。这里是尚未执行的预算，**本次实际所有研究调用均为 0**。没有追加 smoke、独立 VJP 或监视更新。

原 412 固定路径和 24 GiB 总量、64 MiB 日志、512 MiB cache/temp、风险／判据各 32 MiB 继续使用。owner 独立盘点加有界 writer 仍是协作约束：Python hook 不截获原生字节或继承 FD，预留不具跨进程原子性，目录／资源监测是采样；不能声称 OS 隔离、全局硬配额或零超限。

## 实际验证及保存的中间状态

执行了 [准备器](../../assets/prepare_c010_owned_runtime_v1.py)，只编译 AST 和读取源码／已绑定元数据；没有 import 或调用 runtime actor。最终 [v2 静态读回](../../logs/c010_owned_runtime_CPU_20261102_v2/static_readback_v1.json)保存：

- 三份源码静态编译通过；数值导入位于 IO 安装检查之后。
- 原训练／恢复等七个方法没有在新类中覆写；原 checkpoint serializer／RNG 载荷、配对 epoch 顺序 AST 保持；风险主体 AST 保持。
- 196 项旧源码、禁用规格、失败、成功证据及首轮静态快照的绑定核对一致。没有重算旧科学结果或打开其模型／数组载荷。
- owner／研究 worker／评分子进程启动、IO 安装、模型／反向／更新／采样／评分、研究载荷读写、新旧测试全部为 0；未导入 Torch／NumPy。

首轮准备因白名单漏掉已绑定 stdout `.txt` 和精确 `STOP_REQUESTED` 元数据而停止，发生在创建输出目录之前。[失败源与原因](../../logs/c010_owned_runtime_preparation_failure_CPU_20261102/failure_v1.json)保留；修正只增加这两类既有元数据，不增加载荷后缀。此前进度中的“脚本类型”描述不准确，实际是日志和 STOP 收据。

修正后产生的[首轮静态快照](../../logs/c010_owned_runtime_CPU_20261102/static_readback_v1.json)也保留，包括当时三份完整源码。后续源码审阅补上 SETUP 早期截止时间及“先开日志再创建子进程”，因此最终另写 v2 元数据目录，没有覆盖首轮读回。这两轮都是源码准备，不是研究运行或研究自动重试。

[最终禁用方案](../../logs/c010_owned_runtime_CPU_20261102_v2/disabled_owned_runtime_plan_v1.json)中 execution／training／ready／stage bridge 均 false，预算／输出／permit／nonce／launcher 均 null；没有真实活动 grant 或启动命令。旧失败、旧分数、v4 成功证据、默认推理和论文稿均保持。

## 尚未验收与下一步

本轮没有验证真实进程启动器身份、IO 安装后的依赖行为、stdout 溢出／阻塞、所属 PID 清理、STOP 发布、checkpoint 重放、梯度连接、完整评分子进程链或数值质量。代码接齐不意味着 watchdog 或完整运行已经通过。

**下一次非训练推进只做一轮新增 CPU 控制平面 fixture**：使用独立的非研究假子进程，针对握手、stdout 溢出、停滞和 STOP 后所属进程退出验证这条新控制链，明确标记 synthetic/control-only。建议 owner 总 60 秒、单场景 10 秒、树 RSS 256 MiB、日志总 1 MiB；无 GPU、研究规格、研究载荷和模型；不解除真实运行开关，不生成真实训练许可，不扩展或重跑旧语义／导入／研究套件。完成后据实际结果决定是否仍有运行态缺口，不自动排队训练。
