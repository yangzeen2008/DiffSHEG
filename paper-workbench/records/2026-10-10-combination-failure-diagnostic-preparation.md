# E162：联合门失败分项与原始证据导出准备

记录：R-2026-10-10-007；实验E-162；决策D-112。承接[E161真实GPU负终态](2026-10-10-gpu-combination-target-execution.md)。本轮已完成版本化失败观测、证据导出、模型外复核契约和新协议冻结，状态为 **CPU_PREPARED_REAL_GPU_NOT_RUN**。统一82项CPU检查全部通过、0失败/错误/跳过；全程97.743376秒，unittest执行92.194秒。本轮未启动真实GPU或反序列化E9。

E161保持`TERMINAL_GPU_RUN_REJECTED`，真实完整案例0/2、self未开始、更新0。旧run未保存raw/report/result/review，联合门包含梯度坐标与None拓扑、生成/入口输出、B1、原CFM标量及八终点值；具体失败项仍未知。新增CPU夹具的失败定位不能补写成E161真实根因。

## 准备范围与证据边界

新增5份实现放在assets，新增4份测试放在tests/regression；新协议在原86份绑定源码之外，另绑定这9份Python文件及2份既有tests包标记，共11份追加身份。原86份绑定源码、E161协议及sidecar、R006和operations_v2封存历史保持，新协议没有替换旧失败终态。

失败证据包括联合门各分项、逐参数坐标/None/连接零/非有限分类、两路径已有的original/auxiliary/total六张原始梯度map、两路径生成与入口历史、B0/B1及前后状态观察、原CFM与八终点标量、已观察调用计数和阶段。完整stage map、部分累积梯度和失败终点观察分别记录；部分累积的None记为unavailable，其比较与total闭合复算标为BLOCKED，不能冒称断连None或已完成八项参照。已取得的非有限值保留，尚未取得的量明确缺失；失败资料完整性通过仍维持`accepted=false`、`scientific_passed=false`。

执行与导出共用原有每例1800秒/全程3600秒硬deadline，场调用预算cold9600/self10200/合计19800、CPU梯度8GiB及其余资源界限保持。导出上限8GiB、分块上限1MiB，每块/文件/哈希前后检查同一预算，不增加VJP或场调用；ResourceStop一经触发拒绝后续导出，停止或保存中断留下partial资料，不能完成封存。主异常、状态观测异常、证据保存异常与heartbeat关闭异常分别处理，关闭或观察错误不覆盖首因。

B1及model/Adam/execution哈希属于worker记录的观察；模型外复核不重载研究模型，也不由这些摘要声称独立重建了完整状态。导出只保存已经得到的CPU数据，不能保证所有早停位置都有完整六map。

## 最终CPU检查与冻结身份

| 检查 | 实际结果 | 证据 |
|---|---|---|
| 统一CPU回归 | 82/82通过、0跳过；协议10、runner24、runtime11、失败证据37；全程97.743376秒，unittest92.194秒 | [最终回执](../../logs/rollout_combination_diagnostic_cpu_20261010/cpu_checks_v1_receipt.json)、[完整测试日志](../../logs/rollout_combination_diagnostic_cpu_20261010/cpu_checks_v1.log) |
| 标量差异端到端负控制 | CPU cold完整RK4/50实际9600次field calls；已有六raw map与两路径输出导出后，模型外复核定位original_loss门为false，三个梯度门为true，资料有效但科学仍false | 同上runner端到端用例；属于人工构造的合成差异，不是E161真实根因 |
| 失败与边界控制 | 坐标/None/连接零/非有限、部分累积与失败终点分类、分块导出停止、黏性ResourceStop拒绝后续导出、首因不被状态/heartbeat关闭错误覆盖等通过 | 同上runtime与失败证据用例 |
| 旧冻结历史保持 | 测试前后90项literal SHA检查全部通过：86份原源码、旧协议、真实失败tar、R006及operations_v2包；runtime teardown另核对旧sidecar及operations_v1/v2身份 | 最终回执historical_before/after与测试日志 |
| 新协议冻结 | `CPU_PREPARED_REAL_GPU_NOT_RUN`；冻结时禁止torch/models/trainers导入，未反序列化检查点 | [冻结回执](../../logs/rollout_combination_diagnostic_cpu_20261010/freeze_v1_receipt.json) |
| 默认CLI | `VALIDATED_NOT_EXECUTED`、exit0；未创建run目录或启动supervisor，禁止torch/models/trainers/supervisor导入 | [默认入口回执](../../logs/rollout_combination_diagnostic_cpu_20261010/default_cli_v1_receipt.json) |

新[诊断协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_combination_diagnostic_v1/protocol.json)SHA256为`a5eeeb7766b7b7138f4579269e64dbcb1346d635fcfeeb633ecd0f5e6b3f4ce9`。原E161协议SHA保持`ca716ee4ad7b847f6f404b0b936559ae3a71930ca41b4383483c7f4c2ab12da2`；新协议引用旧协议与原失败归档身份，原容差/场调用/时间及资源预算逐值保持。使用入口及复核方式见[CPU准备README](../../logs/rollout_combination_diagnostic_cpu_20261010/README.md)。

本轮不执行GPU、不反序列化E9、不进行优化器更新，不放宽`rtol=1e-4, atol=1e-6`或输出门，不选择科学lambda或启动训练。质量仍`NOT_EVALUATED`、training_authorized=false。完整两例GPU工程任务继续开放。

## westb无卡实例材料查询

用户另提供westb入口后完成只读查询。见[可读材料报告](../../logs/westb_material_inventory_20261010/README.md)及[完整清单v2](../../logs/westb_material_inventory_20261010/inventory_v2.json)。找到冻结E9同SHA、原开放inputs/config/protocol及5份同SHA训练统计；E154/E156/E157/E158历史目录保留。查询根中无E161组合包，E158根对当前86份源码69份匹配、14份缺失、3份不同。

实例无GPU，cgroup限制0.5CPU/2GiB。motion LMDB只读元数据报告38468条、9770000384字节，未逐样本验证；不能据此宣称全缓存质量通过。远端修改0，未研究模型加载、sealed输出访问或部署。该实例可以提供材料，当前资源与目录状态不满足真实GPU组合执行入口。

## 后续范围

E162的CPU准备与协议冻结任务已完成，完整两例GPU检查继续开放。没有E162真实GPU失败清单或成本实测；CPU端到端负控制不会增加真实案例覆盖，也不能定位旧E161实际失败。后续GPU检查须先明确新的执行范围、核对当前目标资源并完成目标CPU预检；当前不会自动重试、扩时、改阈值或进入单步更新、pilot及长训练。
