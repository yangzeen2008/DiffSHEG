# C-010 CPU 控制链首次 fixture：观察竞态 STOP，原控制层未改

日期：2026-11-03。实际运行状态：**UNEXPECTED_STOP_NO_AUTOMATIC_RETRY**。后续源码状态：**V2_SOURCE_PREPARED_NOT_EXECUTED_AFTER_V1_STOP**。

本轮按上一入口执行唯一一次新增 CPU 控制平面 fixture，仅使用独立非研究假进程。原研究运行开关仍关闭；没有调用真实 owner_main／child_main／Context／RuntimeIO，没有安装研究 IO，没有 GPU、模型、前向、反向/VJP、参数更新、采样或物理／质量／风险评分，也没有读取研究载荷或重跑旧套件。

## 实际结果

[首次结果](../../logs/c010_owned_control_fixture_CPU_20261103/fixture_result_v1.json)记录总耗时约 **0.766 秒**，按固定顺序进入前两个场景后停止，没有自动重跑或继续后两个场景。

| 固定场景 | 实际证据 | 当前结论 |
|---|---|---|
| 正常握手与身份保护 | 实际 Python PID 与启动器 PID 分离；正常退出；错误 create-time 被拒；不匹配 create-time 的清理调用未杀死活进程；控制帧不落入普通日志，普通日志 28 字节 | 该新增场景通过 |
| stdout 超额 | 原 `PipePump` 调用原 `BoundedBootstrapSink`，准确产生 `RuntimeError: Bounded startup stdout`；4 KiB 限额下落盘为 0 字节 | 拦截行为已观察；验证器误判导致整个 fixture STOP，不能把场景或全套改写成 PASS |
| 非协作停滞 | 未执行 | 待验证 |
| STOP 与活后代进程清理 | 未执行，假 leaf 创建数为 0 | 待验证 |

两个已进入场景的 owner＋进程树采样 RSS 最大为 59,162,624 字节，约 56.4 MiB，低于 256 MiB 建议上限；这是采样值，不是连续真实峰值证明。单场景上限 10 秒、总上限 60 秒、输出总上限 1 MiB、每条 stdout 日志 4 KiB，没有因失败扩大限额。

## STOP 原因与证据边界

首次[验证器源码](../../assets/c010_owned_control_fixture_v1.py)等待进度时，先在 `while` 条件读取 `pump.latest is None`，随后又读取异步变化的 `pump.error`。泵线程可能已先写入合法进度，再因预期 stdout 超额写入错误；主线程却仍按旧的“无进度”分支处理，把这个预期拦截误报为 `Dummy progress failure`。结果保存了精确的 stdout 超额错误，但没有保存本应随后读取的 progress 快照。

退出统计还有一个观察问题：`all_recorded_owned_PIDs_exited` 使用“整个 cleanup_errors 为空”计算，stdout 泵关闭时再次抛出的预期错误也会使它为 false。这个 false 不能单独证明进程泄漏。

失败后只做了[独立只读进程复核](../../logs/c010_owned_control_fixture_CPU_20261103/post_stop_process_observation_v1.json)：两个场景共 **6 个已记录 PID／create-time 身份均已退出或不存在**，无需补杀，没有再次启动 fixture。该观察保留独立时间点，不能倒改原失败收据为 PASS，也没有证明尚未运行的后代清理场景。

原生产控制层的日志拦截和身份函数没有改动；目前发现的是 fixture 观察竞态及退出状态归因问题，尚无证据表明生产控制层的限额失效。真实 owner／worker 整体运行也仍未验收，不能从本轮局部结果宣布全部可靠。

## 已完成的修正准备，没有再次执行

新建[独立 v2 源码](../../assets/c010_owned_control_fixture_v2.py)，原 v1 源码与所有输出逐字节保留：

- 先读错误，再读进度至局部快照；收到已绑定身份的合法进度后，只将精确的预期 stdout 超额归入该场景的预期信号。
- 分别记录每个 PID／create-time 的退出观察，不再把泵关闭错误当作进程存活证据；其它异常仍停止。
- 仅保留 `stdout_overflow`、`stall`、`stop_descendants` 三个场景；复用已通过的握手收据，不重跑正常握手及其负检查。
- 假进程、发帧及命令 helper 的 AST 与 v1 保持一致；仍直接调用原控制层函数，不修改真实开关或创建训练许可。

v2 只做静态编译与源码／元数据核对。**v2 调用数为 0，v2 实际运行输出目录尚未创建。** [准备方案](../../logs/c010_owned_control_fixture_prepare_CPU_20261103/prepared_fixture_v2_plan_v1.json)及[静态读回](../../logs/c010_owned_control_fixture_prepare_CPU_20261103/source_metadata_readback_v1.json)保存 211 项冻结绑定核对，包括原 196 项、上轮最终交接、真实控制层源码和本次失败／只读复核证据。原禁用规格、STOP、旧分数、论文稿和默认推理均保持。

## 当前下一步

下一次非训练推进只执行**新命名 v2 的一次 CPU 假进程验证**，完成剩余三个控制场景；仍为总 60 秒／单场景 10 秒／树 RSS 256 MiB／总输出 1 MiB。不要重跑已通过的正常握手，不追加其它接口或旧研究检查。意外结果即保存 STOP，不自动重试、延时或排队。

没有新研究运行、模型／IO 安装、载荷、训练或评分授权。完整真实 owner／早期依赖 IO、阶段／调用预算、梯度连接、checkpoint 重放、真实评分子进程链及科学质量仍未验收；本轮没有增加区分“训练不足还是目标失配”的证据，不改变抖动、幅度和姿态问题尚未解决的结论。
