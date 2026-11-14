# C-010 对偶零更新观察：来源鉴权、只读遥测与独立监督接线

2026-11-07。承接[禁用worker及15项合成流程验收](2026-11-07-c010-antithetic-observer-integration.md)。本次完成此前明确缺失的三处源码连接，并用不加载研究模型的进程验证独立停止／清理。**真实观察入口保持关闭，旧18项、15项与C7旧套件均未重跑，训练和质量评价不启动。**

## 新增实现

| 文件 | 行为及证据边界 |
|---|---|
| [来源与角色鉴权](../../assets/c010_antithetic_provenance_v1.py) | 从既有JSON仅选取E9、训练bank及四份训练统计的原绑定；本轮不打开或stat这些数值载荷。未来读取时核对同一只读句柄的大小／内容摘要，读取后再核对；bank固定前16行664..679，并要求HuBERT和语义字段齐全。角色先于载荷访问检查 |
| 同文件ParentAuthenticator | 实际E9模型值、完整Adam状态及1510步、整网布局／参数顺序／FP32／空.grad、原Adam公式参数、科学选项、原九项选择、train模式、输入及归一化张量均核对；实际数值类文件必须来自绑定归档。不接受旧回执作为实际恢复证明；本次只对plain合成对象测试这些比较，未认证真实父点 |
| [只读资源采集](../../assets/c010_antithetic_resources_v1.py) | 延迟采集RSS、可用主存、磁盘及新输出目录用量；拒绝输出链接／junction，限制总量、JSON和单向量。未来owner的nvidia-smi有3秒超时；真实worker只读取已初始化的活动CUDA allocator峰和空闲量。本轮GPU探测用替身，只对主机／磁盘做只读采样 |
| [独立监督](../../assets/c010_antithetic_supervisor_v1.py) | 原控制文件按SHA绑定，仅编译复用原五个身份／后代验证／发现／清理函数，未导入旧激活训练runtime。新owner代码包含独占根、当前nonce、实际worker登记、限时HELLO、独立活动／总额／输出／RSS检查、STOP、有限清理、退出核对及绑定交接；无自动重试 |
| [冷恢复及角色绑定worker](../../assets/c010_antithetic_owned_worker_v1.py) | 源码层复用原A_nine恢复和既有归档loader、IO政策、buffer guard；限制载荷集合及子进程，读取同一父checkpoint的只读CPU moments用于分块公式。原观察主体仅改角色门、活动计时起点及回执字段，反向掩蔽后完整AST相同，数值／九项／事务／规约主体不改。真实工厂未执行 |

监督和冷worker的公开入口仍无条件拒绝。私有launcher／cold restore／worker主体已有代码，但没有签发当前研究角色、单次激活桥、真实claim或执行目录。未来激活桥还须把新入口、当前上下文、来源摘要、登记协议和本独立单次合同绑定；不能调用旧训练许可，不能用fixture角色进入真实恢复。

## 本次验证及保留失败

[新增测试源码](../../tests/regression/test_c010_antithetic_ownership_v1.py)、[驱动](../../assets/check_c010_antithetic_ownership_v1.py)。分阶段证据如下，不能把旧结果改写成成功：

1. [v1回执](../../logs/c010_antithetic_control_CPU_20261107_v1/fixture_result_v1.json)：9项新增单测全部通过，包括选中载荷内容／字段、读取中篡改、鉴权先于访问、实际对象状态比较、类来源、只读资源及公开拒绝路径。三个控制场景均STOP，原因是首版错误要求Popen返回PID等于实际Python PID及其直接父关系；Windows虚拟环境存在包装进程。已登记进程全部退出，没有模型调用。
2. [v2回执](../../logs/c010_antithetic_control_CPU_20261107_v2/fixture_result_v1.json)：保留v1已通过的无关单测，只复核受改动影响的角色测试并新增一个包装进程链测试，2/2通过。复用原verify_descendant确认登记者确属当前启动器，owner再绑定实际PID／创建时间、批准的完整父链、当前nonce和合同；工作进程持续核对该精确父链。控制文件关闭后才发布ready标记，避免读到正在写入的空／部分JSON。
3. [v3闭合回执](../../logs/c010_antithetic_control_CPU_20261107_v3/registry_closure_v1.json)：另补1项新测试，确保bootstrap已登记的身份表原样带入监督和清理，不因换阶段丢失。只重验受此改动影响的带后代场景；6个登记身份全部退出。v2正常交接和单阻塞结果保留，不再重复。

共有**11项不同的新单测**，其中角色旧断言因修复被定向复核一次；不是新科学样本数。先前18／15项均未重跑。

v2实际控制结果：

| 无模型场景 | 期望与结果 | 已登记身份 | 退出确认 |
|---|---|---:|---|
| 正常交接 | PASS_SYNTHETIC_CONTROL_ONLY | 3 | 全部退出 |
| worker无法自行轮询停止 | ACTIVE_DEADLINE，STOP | 3 | 全部退出 |
| worker阻塞且带存活后代 | ACTIVE_DEADLINE，STOP | 6 | 全部退出 |

以上活动时限为**0.6秒的fixture专用短预算**，总额8秒／清理2秒，不是把真实1200／960／120秒合同缩短后执行研究模型。超时STOP是正确的控制结果；监督从独立进程终止已观察、创建时间匹配的子树，不触碰owner或无关进程。最终v3保留登记表后再次确认同类6身份退出。

## 来源与交接规则

[来源提案](../../logs/c010_antithetic_control_CPU_20261107_v2/provenance_proposal_v1.json)只复制此前绑定的7份载荷引用，实际数值读取数为0。原protocol/config等小JSON已按已有摘要读取，神经源码与checkpoint的真实加载留给未来单次角色；不能把proposal中的payloads_verified_now=false和real_state_authenticated=false改称已验收。

真实handoff代码要求：当前合同／nonce／来源摘要一致，worker和标量文件摘要匹配，8前向／8VJP／0更新，无失败或禁止调用，八分支恢复齐全，原模型／BN／hook恢复及共同RNG起点满足条件，实际父认证值匹配当前来源。独立owner还须确认登记身份全部退出。裸PASS文件、旧回执、只报九项名称或数值完成均不能越过这些条件。

这些Python角色／IO检查不是OS安全沙箱。当前无模型进程测试不认证真实CUDA阻塞、allocator峰值、真实恢复性能或完整生产执行；只证明新的监督连接能独立停止不可协作的短fixture。单次真实观察仍会是该新冷工厂／九项路径的首次实际运行，失败必须STOP并保留证据，不能自动修复后重试。

## 实际计数与下一步

本轮未导入Torch，实际GPU查询0，研究训练数组／权重载荷读取0，真实模型／VJP／父Adam方向／优化器实例／更新／生成／质量评分均0。只运行了新来源／遥测单测和stdlib控制fixture，保留全部失败及修复回执。

三个此前缺失的工程连接现已有实现与相应无模型证据，**不再继续添加同类接口／准备检查**。下一步收束为本新观察的独立一次性激活桥：绑定当前上下文、真实entry与来源、实际worker登记、1200秒合同及原8前向／8VJP／0更新范围，先保持关闭；完成后才进入一次真实零更新观察的准入决定。继续不追加训练、不打开封存输出、不重评旧动作，也不把准备完成当成抖动改善或训练目标识别证据。
