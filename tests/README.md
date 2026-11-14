# 本地回归测试

在仓库根目录执行（不连接服务器，也不启动长训练）：

```powershell
.\.venv\Scripts\python.exe -m tests.run_checks
```

VS Code 可运行 `Tests: Regression checks`。

2026-10-10 E161：6个相关模块共87项CPU检查，86通过、1项Linux现场进程清理测试在Windows跳过；unittest51.258秒，含导入55.266秒，CUDA未初始化。见[完整日志](../logs/rollout_combination_preparation_20261010/cpu_checks.log)与[回执](../logs/rollout_combination_preparation_20261010/cpu_checks_receipt.json)。覆盖完整合成RK4/50梯度组合、真实临时进程树资源停止、split NPY逐坐标复核及失败/篡改负控制；无真实GPU检查、研究checkpoint反序列化或训练。此为有界相关回归，不是新增全仓运行。

2026-10-10 E159：项目`.venv`实测可运行；启动时版本全仓436项CPU回归通过（397.746秒，父进程415.09秒），[完整日志](../logs/progress_20261010/regression_all.log)。缓存只读增量后47项相关检查、最终9项`evaluation_entry_checks`另通过。独立eval不训练/覆盖检查点/创建缓存，测试仅使用微型临时模型与合成数据；没有运行研究模型或真实验证评分。历史环境说明与旧137/140计数仍保留为历史记录，不能代表当前运行结果。

2026-09-27 E153：音频/部署契约及相关8个模块共92项通过（6.494秒），[命令与日志](../paper-workbench/records/2026-09-27-training-foundation-contract-implementation.md)。这是有界相关回归，不替代下方历史全仓库状态；使用模拟编码器、临时微型模型和数据，未训练现有研究权重。

2026-10-10 E160：新增`rollout_gradient_combination_checks`的19项CPU测试通过（19.371秒），[最终原始日志](../logs/rollout_gradient_combination_cpu_20261010/regression_final_v2.log)。完整RK4/50合成cold/self另2/2通过；覆盖逐参数梯度、None/连接零、BN/dropout/完整Adam/RNG及异常恢复。模块在上述全仓436项启动后新增，因此单独验证，不计入该次全仓运行；不证明真实模型/GPU质量或吞吐。

| 模块 | 检查范围 |
|---|---|
| `regression/audio_conditioning_checks.py` | 共享解码/逐窗特征、旧算式数值一致性、显式尾窗与面部cache身份 |
| `regression/deployment_contract_checks.py` | checkpoint、面部统计、说话人证据与本地HuBERT身份正负控制 |
| `regression/deployment_admission_checks.py` | 预冻结policy、双历史多指标覆盖、文件身份与CLI拒绝路径 |
| `regression/custom_audio_runtime_checks.py` | 真实custom编排、预检先于模型构造、短片尾窗、实际save/load的部署/面部标记 |
| `regression/motion_repair_checks.py` | 旋转、前缀条件、连续性与损失 |
| `regression/temporal_alignment_checks.py` | 动作、表情、音频时间对齐；含本地真实片段 |
| `regression/training_logic_checks.py` | 统计量绑定、旋转规范、checkpoint |
| `regression/continuity_followup_checks.py` | 训练推理一致性、长音频窗口、推理入口 |
| `regression/training_admission_checks.py` | 数值安全、验证随机状态、缓存失败路径 |
| `regression/joint_temporal_checks.py` | v5 表情时序监督、恢复保护、分项梯度与真实小模型更新 |
| `regression/local_probe_checks.py` | 配对前缀介入、随机流/未来标签隔离、候选损失组缩放、短训配置差异及运动幅度指标隔离 |
| `regression/accumulation_tail_checks.py` | 不等长微批次的样本权重、每轮更新次数和 checkpoint 恢复契约 |
| `regression/windows_loader_checks.py` | LMDB 句柄序列化、真实 spawn 子进程加载及父进程不受影响 |
| `regression/cache_transfer_checks.py` | 有界传输、断点前缀保留、额外数据拒绝及路径边界 |
| `regression/physical_spectrum_checks.py` | 轴角/Euler还原为同一SO(3)的等价性，以及物理角速度低/高频谱口径 |
| `regression/model_mode_state_checks.py` | `UniDiffuser.forward`正常返回与checkpoint式提前退出时恢复共享模式标志 |
| `regression/matched_prior_checks.py` | 实验性手势AR(1)源先验的边缘分布、训练RNG与前缀/自由区共享场契约 |
| `regression/independent_holdout_checks.py` | 独立留出GT的47关节分组、物理频带及提交接缝/段内划分（无模型依赖） |
| `regression/commit_loss_support_checks.py` | v5条件时序损失的提交/前视端点、关节均值权重与10帧频谱分辨率静态契约 |
| `regression/targeted_prefix_checks.py` | 故障窗口选择、负增量保持、嘴部评分区隔离 |
| `regression/exact_replay_checks.py` | 原始条件隔离、随机流中性复制、有效统计量、物理旋转等价及段内/边界分离 |
| `regression/generated_history_checks.py` | 训练历史隔离、模态/随机流配对、历史排布、未来标签隔离、配对比较及目标衔接审计 |
| `regression/offline_repair_checks.py` | SO(3) 目标延续及速度边界、非更新 Adam 方程、BN-only 参数冻结/统计量改变/恢复与非法状态保护 |

E154新增`rollout_stage0_checks`、`rollout_objectives_checks`、`rollout_stage0_runtime_checks`、`rollout_stage0_protocol_checks`及`rollout_stage0_executor_checks`共45项CPU检查；联合既有模式/历史/提交支持共57项通过（2026-09-27，41.577秒），最终协议15项另复跑通过。合成网络实际跑RK4/50及原训练器10分量梯度，未调用真实检查点模型。详见[阶段0准备记录](../paper-workbench/records/2026-09-27-rollout-stage0-preparation.md)。

E154结果复核器`assets/verify_v5_rollout_stage0_results.py`使用NumPy/SciPy独立复算可重建的物理量；增强后`rollout_stage0_result_verifier_checks`的10项合成正负控制通过（6.905秒），包括与PyTorch目标计算的独立数值对照，以及幅度、面部范围和最大相邻角篡改拒绝。复核器不加载研究模型；不足8例明确报未完成，自身历史未保存的入口轨迹及未保存的参数梯度向量均记录为复核限制，不能以报告字段代替独立重算。

E155新增`rollout_stage0_optimized_checks`（11项）、`rollout_stage0_optimized_runtime_checks`（9项）及`rollout_stage0_optimized_executor_checks`（7项），联合原协议15项，共42个不同测试方法通过。完整8组合成CPU差分保持RK4/50输出、十项原始参数梯度和45组报告，calls 80000→70400；四标量参数网络不能证明真实CUDA大模型吞吐或质量。覆盖错切/假片段、None/连接零、日志截断/写失败、Adam/案例/数组身份、部分保存及过滤运行误报。详见[命令、分批耗时及证据快照](../paper-workbench/records/2026-09-27-rollout-stage0-optimization.md)。

E156新增`rollout_cost_probe_protocol_checks`（13项）、`rollout_cost_probe_runner_checks`（12项）、`rollout_cost_probe_verifier_checks`（12项），共37个不同CPU测试方法通过。包括显式CUDA初始化顺序负控、600秒父上限/2200calls、失败不完成、实际局部Jacobian保存、篡改标量L1仍不变的错mask检测等。真实GPU修正版另有121项独立复核、82944个局部梯度值精确通过；局部检查约111→4秒不等于全程/训练倍速，真实完整阶段0仍3/8。见[命令、初启失败及修正后的真实结果](../paper-workbench/records/2026-09-27-rollout-stage0-gpu-cost-probe.md)。

E157新增`rollout_fullcase_protocol_checks`16项、`rollout_fullcase_runner_checks`12项、`rollout_fullcase_verifier_checks`12项，共40个CPU方法联合42.411秒通过；完整GPU单例另有3162项复核、218物理数值比较，补全actualentry的14边界结构项。生成/历史逐字节保持，十梯度摘要与45关系通过预设容差；原始GPU参数梯度未保存，不宣称向量逐值证据。见[完整结果](../paper-workbench/records/2026-09-27-rollout-stage0-fullcase-replay.md)。

E158新增`rollout_tail_protocol_checks`19项、`rollout_tail_runner_checks`10项、`rollout_tail_verifier_checks`12项，共41个CPU方法联合71.128秒通过，覆盖五例预算/顺序/失败停止、完整合成cold/self、原始历史证据与跨批次八例聚合、实际entry物理复算和负例。见[测试回执](../logs/rollout_tail_remote_20260928/cpu_checks_receipt.json)及[实际GPU状态与结果](../paper-workbench/records/2026-09-28-rollout-stage0-tail.md)。本条只报告有界相关CPU测试，不代表全仓测试通过。

2026-09-22 从根目录迁入；历史记录里的旧测试命令保留为当时记录。
现在单独运行某组检查应使用 `python -m unittest tests.regression.training_logic_checks` 这样的完整模块名。
当前 140 项回归通过（2026-09-25，13.079 秒），不代表训练质量已放行，仍须按工作台的 smoke → pilot → 验证门槛推进。
R-017新增的3项无模型检查已在项目专用 `F:\conda\envs\diffsheg\python.exe` 单独通过。旧`.venv`指向不存在的Python39，conda base未装torch；项目专用环境含PyTorch/CUDA。R-018又新增3项checkpoint绑定契约检查，与R-017合计6项在项目环境通过。
本机受限环境中Numba默认尝试写不可写的包缓存，导致`datasets`/`librosa`导入长时间无输出。运行全回归时将`NUMBA_CACHE_DIR`指向工作区内可写目录后，发现137个测试对象：135通过，`cache_transfer_checks`与`exact_replay_checks`因项目环境缺`paramiko`导入错误，模块内用例未执行。**完整回归未通过**，不能把历史140项结果当本轮结果；不应为了绿色统计偷偷跳过两个模块。

根目录 `test_all.py` 是历史模型评估入口，不属于本回归测试集，保持原位。
