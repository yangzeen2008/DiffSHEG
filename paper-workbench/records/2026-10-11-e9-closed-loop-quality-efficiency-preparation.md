# 固定E9的连续生成质量与采样耗时对照：本地准备

记录：R-2026-10-11-007；实验：E-167；决策：D-118。承接D-117的论文质量与效率主线，已把科学设计落实为冻结协议、只读推理执行器和联合评分器，完成本地CPU验证。**真实25步输出和采样耗时尚未产生，当前状态为`FROZEN_CPU_PREPARED_TARGET_GPU_NOT_RUN`。**

## 科学问题与固定比较

固定当前E9权重，比较RK4/50与RK4/25在各自反馈生成历史时的联合质量和实际采样耗时。复用E149已开放的Scott/Lawrence两条train片及144123/244123两个种子；每条链16个34帧窗，首窗提交0–29，后续提交20–29，只把自身上一窗10–29反馈为20帧历史，30–33前视帧不提交、不作为历史。每片每种子提交180帧，即12秒；窗口和种子不是独立源片样本。

与E165固定归档历史的局部比较不同，这里25步和50步各自续写完整链。先做50步暖场，再用50步第一次重复的两种子完整链逐字节重放E149；任何不一致即停止，25步暖场和新输出均不开始。此门尚未真实执行，不能把CPU归档检查写成模型重放通过。

每条件、每种子保留三次同步采样计时，步骤顺序为50/25、25/50、50/25；全部12条重复、192个窗口时间保留，重复输出必须逐字节一致。计时范围为预计算Mel/HuBERT下的模型采样，包含观察hook开销，排除条件准备、检查点加载、音频预处理、D2H和渲染，不作端到端延迟。解析调用量为28800加暖场300，共29100；未来由实际encoder hook复核，本轮真实模型调用为0。

评分预声明42条质量面板、21条配对变化、6条GT恒等控制和18条两种子距离描述。覆盖严格旋转PCK、SO(3)姿态误差与尾部、手臂/左右手指的速度/jerk代理/30帧幅度、入口与段内支持、原值51脸及嘴/颌等区域。每条链、每个阶段先差分再合并，GT分母近零时倍率为空并保留分母；没有整体接受阈值、最佳种子选择或默认晋升。

## 已完成的实际本地验证

| 验证 | 结果与范围 |
|---|---|
| 既有数据与历史链 | 230400个生成历史前缀坐标逐字节一致；目标重叠/完整拼接一致；GT解码旋转最大误差3.487e-6°、表情4.196e-8，CPU 0.328秒 |
| 当前身份冻结 | 12项输入、80项当前源码；原E149生产集合69项，4处历史变化明确列出；1,878,148,394字节E9检查点流式SHA一致，未反序列化 |
| 契约/执行器/评分器 | 46/28/41项，共115项CPU检查通过；原始日志及开发期旧日志保留 |
| 实际默认入口与拒绝门 | 两个默认入口仅校验，无Torch/模型导入；未就绪推理与生产评分均拒绝，未创建`runtime/`目录 |
| Windows父监督接口 | 实际无Torch睡眠子进程触发0.5秒墙钟停止，含清理0.578秒，清理确认、无剩余运行PID；仅CPU停止接口证据，未验证Linux或GPU目标 |
| 旧输出双置身份烟测 | 同一份旧50步结果放入两个标签，配对指标全同，CPU 1.406秒；旧E9手臂RMS39.942848995°、嘴/颌RMSE0.064048455695与E166交叉一致。完成/计时为合成夹具，**不是新25步或实测加速** |

准备阶段协议SHA为`601afd09a468c7996a1eb10486b8176b2f36d4f86677502ced577fc58cad5373`。默认`execution_ready=false`、`target_preflight=null`。未来推理停止上限是900秒（含加载、保存、清理）、30000次场调用、2GiB CUDA allocated、8GiB主机RSS和32MiB原始导出；这些是停止预算，不是已测生成成本。CUDA观察/分配器约束不声称硬物理VRAM强停。CPU评分另有共享60秒/1GiB/32MiB上限，贯穿所有哈希、读取、统计、复核与发布。

根辅助核验先后误判正常`None`返回及误用E166分组名`arms`，两次失败及修正入口均留存；最终v3完成，未改研究源码或冻结协议。冻结源码/测试、181项既有证据及论文正文保持，未连接服务器、使用GPU、构造优化器、更新权重或读取sealed输出。

## 产物与下一步

- [冻结协议](../../bvh_output/official_diffsheg/e9_solver_closed_loop_v1/protocol.json)、[最终准备与真实入口核验](../../logs/e167_solver_comparison_20261011/preparation_receipt_v3.json)、[开放数据审计](../../logs/e167_solver_comparison_20261011/archived_input_audit_v1.json)。
- [契约](../../assets/e9_solver_comparison_contract.py)、[准备器](../../assets/prepare_e9_solver_comparison.py)、[只读执行器](../../assets/run_e9_solver_comparison.py)、[联合评分器](../../assets/analyze_e9_solver_comparison.py)。
- [契约46项日志](../../logs/e167_solver_comparison_20261011/contract_checks.log)、[执行器28项日志](../../logs/e167_solver_comparison_20261011/runtime_checks.log)、[评分器41项日志](../../logs/e167_solver_comparison_20261011/metrics_checks.log)、[Windows实际停止回执](../../logs/e167_solver_comparison_20261011/owned_cpu_stop_fixture_v1/supervisor_receipt.json)、[旧输出烟测v2](../../logs/e167_solver_comparison_20261011/metrics_identity_smoke_v2.json)。
- [根核验失败v1](../../logs/e167_solver_comparison_20261011/entrypoint_check_failure_v1.json)、[v2](../../logs/e167_solver_comparison_20261011/entrypoint_check_failure_v2.json)、[未改研究源的最终核验入口](../../logs/e167_solver_comparison_20261011/check_frozen_entrypoints_v3.py)。

下一项是目标GPU现场环境/设备身份与所属进程墙钟/RSS停止证明，再冻结新的执行就绪协议，执行一次有界只读对照并独立复算全部质量与计时。当前CPU准备协议不能直接启动生产推理，不自动重试或扩预算。两条已见train片只提供开发证据；正式主比较/效率表和正文保持原样，合并VJP科学FAIL/完整0/2及训练准入不变。
