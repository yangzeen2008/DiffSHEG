# C-010：生产收据、owner与最终评价接通

本轮将已有C/E生产worker/scorer主体接入新的生产owner和原C/E最终评价，完成**8种受控进程场景、16项整链/资源扫描检查，以及5项严格读回检查，共21项新检查**。新检查没有加载真实模型、真实bank、真实标签或动作数组，没有自动微分、优化器更新或物理评分计算。此前40/14/24项套件没有重跑；本轮调用的是已实现阶段主体和明确的元数据替身依赖。

**免训练的这项接线及联调已收束。真实执行、训练授权、真实质量评价仍关闭；没有新增“训练不足或目标不匹配”的实验证据。**

## 连接的完整路径

`utils/c010_ce_production_owner.py`现在消费真实生产schema的worker、capture index、scorer seal和metrics，不将旧合成schema换名：

1. owner创建独立Windows Job/watchdog，将子进程加入Job后才释放握手。两阶段均退出且Job清空后，才进入终态评价。
2. worker完成后，owner固定它验收时的seal、原窗口join与全部56份监测/更新readout摘要。6份头快照和32份capture文件也逐一验证绑定；owner仅校验字节，不加载权重或数组。
3. scorer必须消费owner先前接受的worker seal及其worker/capture index版本。即便重写worker结果、worker seal及scorer输入摘要使其内部相互一致，也不能替换owner固定的版本。
4. 最终证据从已接受的worker计数、监测和初始化、scorer指标以及owner实测阶段时间/内存/回收状态组装，再交给**原字节未改的C/E评价器**。不会把模拟计数改成observed，也不因进程正常结束而改写科学退步结论。
5. 完成收据绑定token、生命周期、两个阶段seal、证据和决定。`utils/c010_ce_production_consumer.py`进一步逐字段核对运行账与原始阶段收据，重验固定生产源码和实现约束声明，拒绝完成后改分。

实现约束声明来自被冻结的组件实现及生产者收据的检查，例如原九项读数、16份更新导数范数声明、双完整自身历史生成声明、28次延迟标签回调、同初始头和空Adam。**这些不是外部独立的梯度/轨迹认证**；完成收据始终保留`producer_authenticated=false`。本轮这类科学值都是合成数据，真实OS身份、阶段时间及进程回收才是实测。

公共生产owner入口、真实worker/scorer入口和直接调用真实origin的owner均保持禁用，在创建目录、读取token、资源或模型之前停止。既有冻结协议不改flag，最终评价器仍拒绝真实`prospective_run`，无自动队列、重试或扩展训练。

## 实际发现并修复的发布竞态

首轮正常场景发现：原资源扫描器列举到`bounded_json`的临时文件后，该文件恰好被原子改名；`lstat`将它判为文件丢失，触发安全停止。此时worker被回收、scorer未启动，Job清空。[失败记录](../../logs/c010_ce_production_owner_20261025/attempt1_failure_review_v1.json)及修复前owner源保留。

旧扫描器和旧生产入口保持原字节。新`utils/c010_ce_live_outputs.py`及生产runtime v2只允许一种恢复：**严格匹配`.json.partial_`加16位小写十六进制后缀的临时文件已消失，并且同目录存在可检查的普通已发布JSON文件**，则按后者计数。缺少普通文件、非法临时名、缺少对应成品、成品是目录、reparse/越界或访问错误仍停止。实时扫描是保守大小估计，不宣称原子目录快照；保留时间、RSS、输出/日志上限和owner/STOP检查。

5项定向扫描检查覆盖该竞态及严格拒绝分支，并检查新入口不绕过关闭门。之后仅运行修复版新整链场景，未重跑任何旧套件。

## 本轮结果

[整链16项检查](../../logs/c010_ce_production_owner_20261025/attempt2/offline_review_v1.json)中的8种生产schema场景：

- 正常完成只得到`SYNTHETIC_TEST_ONLY`。
- 合成世界手部代价退步仍给E组`REGRESSION_STOP`，整体保留收益与退步，不晋级。
- 合成原目标控制未有效下降，仍判为干预不足，不能归因目标不匹配。
- 错误前序版本、连同摘要一起重封装、末阶段修改更新readout、缺失头快照，均阻止发布完成收据。
- 完成后修改决定，消费者读回拒绝。

[严格消费者5项检查](../../logs/c010_ce_production_owner_20261025/consumer_checks_v1/offline_review_v1.json)验证3份未篡改完成记录可读回、已发布决定篡改被拒绝、生产源码绑定变化被拒绝。源码变化仅通过替换本地binding观测注入，未改动真实源码或重启子进程。

修复后启动8个worker、7个scorer、8个watchdog，共23个有界无模型子进程；加上保留失败轮的worker和watchdog，本轮总计25个，相关Job均已清空，watchdog均回收。整链使用20/25/30秒的短fixture截止时间，原协议资源限额和总预算保持不变。

数值来自已保存的合成C/E JSON；假后端聚合153824场调用和各8步的元数据，不执行这些模型调用或创建Adam。捕获/快照为明确的文本占位内容，物理指标计算由假依赖替代，不能成为新的实际模型成绩。

## 后续边界

生产schema的阶段主体、owner、评价映射和严格读回已接通。后续进入新版本源绑定与运行准入审查，需明确保留旧协议、预算与来源边界；不再重复本轮接口或既有组件研究。任何真实C/E生成、梯度、更新或原始数组物理评分都没有在本轮执行或获准。原真实八步`REGRESSION_STOP`、旧评分及论文保持。

[最终交接](../../logs/c010_ce_production_owner_20261025/final_handoff_v1.json)。
