# C-010：带哈希交接的无模型整链联调

2026-10-25。承接[运行适配](2026-10-25-c010-es-owned-runtime-adapter.md)，本轮完成“自有worker → 独立scorer → owner最终判定 → 完成凭据读回”的**元数据整链**联调。状态为`SEALED_MODEL_FREE_CHAIN_PASS_EXECUTION_DISABLED`。没有读取真实权重／bank，没有导入Torch／NumPy／models／trainers／datasets，没有生成动作、AD或参数更新。

## 1. 本轮修补的交接缺口

上一版具备进程与输入适配，但owner直接读取阶段文件，尚未把本次尝试身份和逐阶段消费的文件版本连成一条可读回的交接链。单独有一个评分JSON，不足以证明它来自本次完整、已清理的运行。

新增[交接与owner组件](../../utils/c010_es_sealed_attempt.py)，以及保留旧v1主体的[运行v2入口](../../assets/c010_es_owned_runtime_v2.py)：

- worker完成后写阶段seal，绑定本次nonce、协议SHA、证据origin、结果文件、捕获清单及其文件hash。真实模式另绑定场调用／标签流水；失败seal标记STOP并保留部分计数，不伪造完整预算。
- owner先核对固定两组×16个第8步捕获身份，再决定是否启动scorer；缺例、重复、错来源或错尝试不会进入评分阶段。
- scorer记录它实际消费的worker seal、worker结果及捕获清单的hash。owner在最终判定前再次验证这些绑定，拒绝消费之后被替换的前序文件。
- 最终阶段还要求worker／scorer的自有进程receipt、放行文件中的PID／FILETIME身份和nonce一致，两个阶段成功退出且Job无残留，watchdog完成清理。
- 完整数值评价通过结构校验后，才发布新evidence、decision与**终态完成凭据**。评价中的真实质量退步可以作为完整实验结果保留；运行不完整则不发布完成凭据。输出存在不等于具备资格。
- 下游`read_completion()`再次核对完成凭据、阶段seal、decision／evidence和前序绑定。完成后修改decision也会被识别，不能只按文件存在判断成功。

这里的seal是hash绑定记录，**不是数字签名，也不能认证恶意producer**；原评价器的`producer_authenticated=false`保持。它解决本工作流的跨阶段错用／缺失／版本变化检查，不扩大统计结论。

## 2. 模拟证据不会成为实际运行证据

真实v2入口仍在创建目录、启动进程或访问payload之前调用原`enabled_plan()`；冻结协议及三个执行标志均未修改。`--describe`已实际返回`SEALED_OWNED_RUNTIME_IMPLEMENTED_EXECUTION_DISABLED`。

本轮整链由[专用验证脚本](../../assets/verify_c010_es_owned_chain_v1.py)运行独立fixture子模式，没有调用真实worker／scorer主体。它只复用之前保存且核对hash的**合成指标JSON**，不重跑旧接口、目标研究、场调用探针或物理评分。

fixture捕获清单使用独立schema，不包含动作数组路径。模拟场调用192,000、模拟各8步只存在于明确标记的评价输入字段；阶段seal、完成凭据与最终报告的**实际模型调用／实际更新均为0**。合成case即便满足数值规则，decision状态仍只能是`SYNTHETIC_TEST_ONLY`，完成凭据只能是`SYNTHETIC_COMPLETE_ONLY`，真实动作质量标记为未评价。

## 3. 10种整链场景、13项检查通过

最终[revision2结果](../../logs/c010_es_owned_chain_20261025/revision2/offline_review_v1.json)记录 **10种整链场景、13项检查通过**。每种场景使用新目录、独立Job／watchdog、实际隐藏的元数据worker和需要时的独立scorer；真实调用预算没有被消费。它们复用上一轮通过的进程原语，验证新的跨阶段衔接，未重跑原27项单元／生命周期套件。

| 场景 | 整链行为 |
|---|---|
| 正常合成指标 | 生成可读回的合成完成凭据；数值分类为有限增量支持，仍非真实质量通过 |
| B有收益但一项世界手部成本退步 | 完整保留`REGRESSION_STOP`及“有收益但不晋级”分类，不能被合并收益掩盖 |
| 捕获清单缺一例 | worker记录保留，owner拒绝启动scorer，无完成凭据 |
| worker seal使用别次nonce | owner在交接处拒绝，无scorer或完成凭据 |
| worker seal使用错误协议SHA | 同上，不冒用旧协议身份 |
| 合成seal改标实际origin | 同上，不能将fixture洗成observed运行 |
| scorer在完整worker之后失败退出 | 保留worker seal、scorer部分文件、stderr和STOP seal，Job清理，无完成凭据 |
| scorer消费后前序worker文件被改动 | 前序hash复核拒绝，即使scorer已正常退出也不完成 |
| scorer生成少一例指标 | 两个进程均完成和清理，但最终评价结构校验拒绝，保留bundle失败记录 |
| 完成发布后修改decision | 首次完成读回通过；故障注入后再次读回被拒绝，完成文件存在也不能继续使用 |

故障注入前的文件另存`.before_injected_fault`，不覆盖旧实验。最后一项是刻意在fixture中破坏已发布输出，报告明确记录该场景`completion_currently_valid=false`，不会把它作为仍有效的正例。

首轮9种／11项已通过并保留，revision2新增终态独立读回和发布后修改检查。最终没有通过省略失败场景或放宽原数值门来完成验收。

## 4. 证据边界与当前状态

本轮验证的是进程间记录连接、自动判定与故障收束，**没有验证真实E9加载、完整生成、模型梯度、Adam更新、真实捕获数组到物理指标的独立重算或实际质量改善**。完整真实链仍未执行，用户“暂不追加训练”的约束保持；没有训练、后续批次或重试队列。

原v1运行主体、上一轮进程／输入组件、旧指标／评分源、论文与旧实际`REGRESSION_STOP`保持原hash。工作台检查仍只有既有“致谢”缺章和30项开放任务。产物与完整性读回见[最终交接](../../logs/c010_es_owned_chain_20261025/final_handoff_v1.json)。免训练准备已经收束到一套可审查的运行及交接实现，不能把继续增加同类fixture当成真实质量进展。
