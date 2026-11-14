# C-010：独立最小更新角色、双微批主体与 CPU 准备

2026-11-07，承接已通过的 v5 零更新通路。本轮完成**默认关闭的独立训练角色／服务、API 限额和最小更新主体**，新增 7 项非神经 CPU 控制验证通过。没有导入 Torch、启动研究 worker、执行真实前向／VJP／参数更新或评分；旧套件未重跑。

## 本次完成的具体范围

新的 `MinimumUpdateLease` 使用独立 contract／grant schema、`MINSTEP_I`／`MINSTEP_AT` 阶段和 `ONE_ORIGINAL_ADAM_UPDATE` scope，每组严格 4 根前向／4 VJP／1 更新／1 诊断快照。旧零更新 grant 不能进入新角色，新 grant 不能通过旧零更新 lease；不存在扩大旧权限的字段开关。实际所有权复用已验收的创建身份 provider，默认仍需真实 worker／owner 绑定；本轮 CPU 仅使用显式合成身份，未发放真实角色。

新 `MinimumUpdateAPIs` 将动作固定为 `PAIR_0 → PAIR_1 → UPDATE → ROUNDTRIP`。原优化器恢复只允许构造一次，两对各两次 VJP，只有原 counter 已证明两个微批／四分支完成、处于原累积 READY 边界时才开放 UPDATE；只包装已绑定 runtime 的**原 clip 函数与该实例 Adam.step**，不替换裁剪或 Adam 数学。完成一次更新后只允许一次序列化。Tensor.backward、autograd.backward、通用 Optimizer.step、额外 grad／step／save 均不开放。

失败动作先消耗额度，再保留失败状态；如果 Adam 调用抛错，`step_attempts=1`、`step_completed=0` 和 native `possible_partial_step=true` 保留，禁止重试。后续真实 owner 不能把这种状态写成“确定未改变参数”；不做参数回滚或自动恢复。

新文件守卫沿用原读写隔离与字节路径处理，只将诊断 checkpoint 的命名 seam 改为当前组精确的 `minimum_update_I.tar`／`minimum_update_AT.tar` 及其同名 partial；旧 probe 文件名、另一组、额外变体拒绝。元数据发布、train 只读、sealed／越界保护沿用旧策略，没有为训练增加验证集、质量标签或任意输出权限。

`MinimumUpdateServices` 私有初始化复用原服务 initializer 的 code object，替换为新 IO；新角色动作和 API guard 独立接入，公开初始化及运行入口仍拒绝执行。没有修改旧 v5 或更早源码。

## 默认关闭的真实主体：两微批、一次更新，不伪装完整 epoch

新增私有主体复用已真实通过的 v4 原字节冷恢复工厂、原完整九项 runtime、原 epoch10 数据顺序与 I／AT 随机日程。各组只取前两个 batch128 微批，每微批顺序双分支，以原累积权重每分支 `1/4` 进入梯度，再调用一次原 clip0.5／Adam。

主体要求 Adam 从 1510 到 1511、所有梯度在更新后为 None、原两处 BN 的 `num_batches_tracked` 各增加 2；另比较**仅参数**的哈希，防止把 BN 缓冲改变冒充参数更新。然后序列化并 CPU mmap 重载核对更新后的 encoder／Adam、计数及元数据。

快照明确 `epoch_in_progress=10`、`completed_epoch=false`、`clean_update_boundary=true`、`ep=9`、`total_it=3012`、`automatic_resume=false`。它是部分 epoch 的干净更新边界诊断，不能伪装完成 epoch10 或正式训练端点。失败只清理本进程梯度／资源，不覆盖旧 E9、不回滚已尝试更新、不重启。

**以上是代码与静态绑定，不是真实 Torch 更新的实测。** CPU fixture 使用手驱动 counter 和假 API；其中模拟的 Adam 调用不是实际参数更新。尚缺新的 owner／bootstrap／登记、MINSTEP 监督与完成回执接线，不能运行真实主体。

## 7 项新增 CPU 验证

1. 新旧角色相互隔离，扩大为两次更新或完整训练动作拒绝。
2. 仅当前组的精确新诊断文件／partial 可写。
3. 假 API 的四次 grad、一次原 clip 包装、一次假 Adam、一次 save 精确闭合，退出恢复 patch。
4. 两个微批完成前 UPDATE 拒绝。
5. 额外或越界 autograd 在外部调用前拒绝并标记失败。
6. 模拟 Adam 部分失败消耗额度，保留 possible_partial_step，不能重试。
7. 第二次 UPDATE 拒绝。

新主体声明已编译，公开入口拒绝；50 份候选来源绑定冻结，其中原 48 份逐字节保持。没有重新运行 v5、旧噪声观察或旧接口测试。

## 有界合同提案与当前决定

I、AT 各从同 E9／Adam1510 独立冷恢复，顺序驻留；总 **8 根前向／8 整网 VJP／2 更新／2 诊断快照**，生成／质量评分为 0。保留原 FP32、完整九项、LR2e−5、平均后原 clip0.5、第一分支 BN／其它 RNG 提交。

时间总上限 1200 秒，固定分配准备120／I420／AT420／发布120／清理120；RSS16 GiB、CUDA allocated10／reserved11 GiB、输出8 GiB、单文件3 GiB及60秒遥测不变。它们是拟执行硬上限，不是资源预留或实际更新峰值验收；clip／Adam 的实际临时量尚未实测，达到上限必须 STOP，不放宽保护。

当前状态 `CPU_PREPARED_NOT_ACTIVATED_NOT_YET_LAUNCHABLE`。plan 的 training role flags 是拟接线角色的界限声明，不代表已经签发的 grant。当前没有训练激活、owner、claim 或真实输出根；也没有各755步大对照的启动许可。

下一只接新 owner／MINSTEP 阶段监督／完成验证和当前激活绑定，定向验证这部分新增交接，不重跑本轮7项或 v5 已通过项目。通路与预算完整后，可依据用户“训练看情况追加”的现有条件授权判断这一有界最小训练的执行，不沿用永久禁训，也不自动扩大到正式长训。

这一步补的是新训练通路的必要技术缺口，不提供 AT 质量或抖动因果结果；已有 [等成本学习设计](2026-11-07-c010-antithetic-equal-compute-learning-design.md)、原评价门、全部质量代价和历史 STOP 保持。

证据：[新增 CPU 结果](../../logs/c010_antithetic_minimum_update_CPU_20261107_v1/result_v1.json) · [静态来源与关闭入口](../../logs/c010_antithetic_minimum_update_CPU_20261107_v1/static_body_binding_v1.json) · [未激活合同提案](../../logs/c010_antithetic_minimum_update_CPU_20261107_v1/plan_v1.json) · [准备态服务定义](../../logs/c010_antithetic_minimum_update_CPU_20261107_v1/definition_v1_prepared.json) · [原48来源及验收保全](../../logs/c010_antithetic_minimum_update_CPU_20261107_v1/preserved_bindings_v1.json)
