# C-010：C/E进程监护与独立证据交接的无模型联调

本轮接通并验证C/E的**合成JSON worker→scorer→owner链路**：12种独立场景、14项检查通过，受控进程和Job清理均完成。真实模型调用、自动微分和优化器更新均为0；未读取真实权重、训练bank、标签或动作数组。旧测试套件未重跑，原C/E协议和40项评价规则保持原字节。

这完成的是新比较身份下的元数据/生命周期封装，**没有执行真实C/E供给式训练worker、部署捕获或CPU原始数组物理评分**。不能把此结果写成实际动作质量通过，也不将历史协议的`execution_ready=false`改为true。

## 实现

- `utils/c010_ce_sealed_attempt.py`使用新的C/E阶段seal、运行态、capture index和完成收据schema，复用既有Windows Job、精确PID创建时间、启动握手和watchdog基础设施，不沿用A/B证据身份。
- owner先将worker放入自己创建的Job，再释放启动握手；worker退出且Job清空后才交给scorer。watchdog独立监督原owner、STOP和绝对截止时间。scorer还受单独评分限额约束，整体worker截止时间覆盖CPU阶段。
- 每一阶段读取前序的同一批已校验字节；owner保存自己验收时的seal摘要。后续即使把worker结果、seal和scorer输入一起重新计算摘要，也不能替换owner先前接受的版本。
- 完成收据绑定owner token、生命周期、两阶段seal、证据与决定。消费者必须重新读回并验证绑定、来源、清理、前序关系与决定；孤立的评分JSON不算完成。
- 哈希交接只保证本地文件内容/版本对应，**不提供独立生产者认证**。合成计数、监测损失和质量值继续明确标记为模拟；OS进程身份、阶段时间和回收是本轮实际验证。
- `assets/c010_ce_owned_runtime_v2.py`公共入口保持关闭，在分配输出或创建进程之前停止；fixture owner也拒绝`prospective_run`。没有新增训练许可、自动队列或重试。

## 实际验证

[合并验证结果](../../logs/c010_ce_owned_chain_20261025/assembly_review_v1.json)包含：

1. 正常交接只返回`SYNTHETIC_TEST_ONLY`，有限监督路径支持仍明确不等算力。
2. 原目标控制未有效优化时，仍判为干预不足、无法区分。
3. 合成世界手部代价单项退步时，保留`REGRESSION_STOP`，不因核心项改善而晋级。
4. 缺少捕获、错误attempt nonce、旧A/B seal、评分失败、缺少评分片段均阻止完成。
5. 重写前序并连同消费摘要重新封装，owner固定版本仍拒绝。
6. 完成后修改决定，消费者读回拒绝。
7. worker收到STOP和scorer超过其短时限时，都停止并清空Job，不能发布完成收据。

共启动13次有界、无模型owned attempt，含保留的故障构造记录：13个worker、9个scorer、13个watchdog，共35个实际子进程。全部已退出/回收，无剩余Job成员。验证使用30/35/40秒的worker/watchdog/owner短限额；评分通常10秒，超时场景1秒。原协议4小时上限未改变，未做GPU资源探测或模型性能推断。

## 保留的失败与避免重复

首次命令因嵌套输出父目录未创建而在任何受控进程启动前失败，已改为创建父目录但保持attempt目录独占；[启动失败记录](../../logs/c010_ce_owned_chain_20261025/bootstrap_failure_v1.json)保留。

第一批前8种场景通过，第9种重写前序的场景被更早的字节绑定检查拒绝，未触及原本要验证的owner固定摘要检查。该次测试因预期检查点不符而停止，相关Job已回收，[部分结果及旧测试源](../../logs/c010_ce_owned_chain_20261025/attempt1_partial_review_v1.json)保留。之后只补足该故障构造，并运行剩余4种场景，[剩余检查6项通过](../../logs/c010_ce_owned_chain_20261025/remaining_checks_v1/offline_review_v1.json)。前8种进程场景没有重跑；合并时重新读回其既有收据和摘要，确认公共链路代码未变。

## 当前边界

无模型证据链这一项已收束。后续工程缺口是将真实C/E供给式worker、部署捕获和独立CPU数组评分的生产入口接入这套封装；它们已有组件代码，但本轮没有实际运行或完成其整体验收。任何真实模型/优化器尝试仍受原来的“不追加训练”约束，本轮不启动。

[最终交接](../../logs/c010_ce_owned_chain_20261025/final_handoff_v1.json)。原真实八步`REGRESSION_STOP`、论文、旧评分及旧C/E冻结协议均保留；没有新增根因或质量结论。
