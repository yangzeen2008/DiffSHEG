# C-010 完整I／AT对照：可执行交付与正式启动审阅

2026-11-07。本次将剩余owner／worker、登记、两类bootstrap／遥测、端点／closure及完成退出连接作为一个端到端工作单元完成。已交付完整运行入口及启动模板，未启动正式模型实验。本次真实训练、生成、质量评分及新增质量证据均为0。

## 实际交付

完整入口为 `assets/c010_antithetic_full_pair_once_v1.py`，CPU评分入口为 `assets/c010_antithetic_full_pair_cpu_entry_v1.py`。owner依次发行独立I、AT和评价合同；两组只从原E9／Adam1510恢复，先确认前组完成及退出，再启动下一组。训练沿用原五轮循环；两个固定e014文件和本family训练closure发布后，才进入独立评价子树。

owner使用已准备的共享32 GiB额度和发行截止监控；归一训练文件遥测及评价pipe遥测，继续执行原60秒新鲜度和阶段／消费者截止。CPU子身份在实际观察后登记到当前评价registry，纳入owner的创建时间匹配退出核验，避免短命子进程在周期扫描之间退出而遗漏。CPU角色必须自然退出；清理时仍活着、需要强制结束的角色保持STOP。

完成检查绑定当前worker／nonce／合同、实际native与API计数、五个完整epoch文件及每文件全量磁盘SHA；两个初始恢复锚点必须一致。原父文件在启动、训练结束和评价结束重哈希。评价保留完整旧数学及五核心／2890成本规则，并观察原RNG恢复目标及运行flags，未引入新随机数。native缺失或可能部分更新时认证保持null，同时保留已知完成前缀；清理错误不覆盖原停止证据。

此次实际接线解决了三个会阻挡执行的问题：原full服务先创建learning目录、OwnedOutput又要求目录不存在；极快worker在监控确认其存活前已经退出；原RNG观察若调用尚未由archive安装的nested_hash会过早失败。现分别由新桥返回未创建路径、原截止内的monitor_ready交接、直接比较RNG状态解决。旧57份运行源码保持；两份新入口加入后为59份候选运行来源，不重做原数值研究。

## 必要新增验证及范围

初次最小集成的前4项纯控制有逐项progress回执：默认未授权启动拒绝、learning目录交接、恢复观察callback、未知／部分native认证。首次真实stdlib worker交接因过快退出STOP，原进度、源码和停止记录保持；修复后只续接实际transport部分，没有重跑前4项。

续接已真实运行I、AT、评价三个stdlib actor，并在评价actor下再启动一个stdlib CPU角色；另运行一个登记后故意退出的失败actor。已检查文件bootstrap、pipe遥测归一、五个极小控制文本文件SHA、CPU后代registry、创建时间匹配退出及失败不重试。另对archive hash helper尚未存在的RNG观察做一次定向检查。公共正式入口也实际执行过默认拒绝：start_REQUIRED为false时，在创建正式root／claim前退出。

**这些actor没有运行模型。** 所有3010／755／24768及31-role账本都是为了检查完成包结构的fake值；实际只运行一个CPU role，没有运行30个评分器、JSON决定器或神经网络。tiny `.tar`是控制文本，不是权重。原完整模型路径首次运行仍未被这一集成“提前证明”，实时GPU／主存／磁盘准入也仅在正式启动时检查。旧模型smoke、已通过数值套件及CPU角色研究均未重跑。

## 本次待批准运行

| 项目 | 冻结范围 |
| --- | --- |
| 原父点 | E9／Adam1510，I与AT各自独立恢复 |
| 训练 | 原完整九项、FP32、LR2e−5、clip0.5；各epochs10–14／755更新 |
| 训练调用 | 两组总6020前向、6020整网VJP、1510更新；10份完整epoch快照 |
| 评价 | 原30条生成后开标签；24000生成＋768固定风险前向；完整原自动评价 |
| 判断 | 五核心及全部2890成本、原收益与退化门；不改容差或总分、不挑中间端点 |
| 时间上限 | 总10800秒（3小时），I／AT各2700、评价4200，原准备及清理保留 |
| 资源上限 | RSS16 GiB；CUDA allocated10／reserved11 GiB；family32 GiB、单checkpoint3 GiB |
| 启动空间 | 至少48 GiB可用＝family32＋旧评价16空闲，非额外写权限 |
| 失败 | 保留STOP／claim／部分计数；不自动重试、续训、加步或扩预算；预检失败也消费本次身份 |
| 结果 | 生成完整数值对照及自动评价；不默认推广模型或改正式推理 |

完整入口现在可以接收审阅后的授权context。`logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/start_REQUIRED_v1.json` 仍为正式启动false、user_instruction null，实际执行会拒绝。正式root不存在，没有当前owner、grant、claim或研究进程。

收到用户明确启动这一次完整对照后，另存包含该原话的 `start_AUTHORIZED_v1.json`，保持同一定义、预算与唯一root，运行同一入口；无需再问接口或重复确认时长。当前待办只剩这一项正式启动决定，不再继续制造准备轮次。此前“训练看情况追加”保持有效，但不自动等于这一次3小时完整对照的启动许可。

证据：[执行审阅及具体命令](../../logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/execution_review_v1.json) · [完整定义](../../logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/definition_v1.json) · [默认拒绝启动实测](../../logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/default_start_refusal_v1.json) · [真实stdlib交接及退出](../../logs/c010_antithetic_full_pair_integration_CPU_20261107_v2/result_v1.json) · [首轮停止／逐项证据](../../logs/c010_antithetic_full_pair_integration_CPU_20261107_v1/STOP_v1.json) · [来源及增量证据索引](../../logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/evidence_index_v1.json)
