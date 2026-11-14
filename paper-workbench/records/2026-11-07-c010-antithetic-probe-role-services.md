# C-010 零更新角色、文件服务与启动登记：准备完成，模型验收未激活

2026-11-07。状态：`PROBE_ROLE_IO_PREPARED_NOT_ACTIVATED`。接续[配对CPU集成](2026-11-07-c010-antithetic-pair-cpu-integration.md)，本轮实现新进程的零更新角色／文件服务、启动登记fixture及真实验收体，并冻结一次有界零更新提案。**没有导入Torch、加载研究模型／训练载荷／梯度向量、执行真实前向／VJP／参数更新、生成动作或评分。** 只新启动了一次标准库角色／IO子进程fixture，未启动研究worker。

## 角色与文件访问服务

`c010_antithetic_probe_services_v1.py`实现创建时间绑定的`ProbeLease`与`ProbeServices`。角色必须绑定同一合同摘要、nonce、stage、owner／worker PID及创建时间、实际owner祖先链、owned根和固定截止；不能拿旧许可、另一组身份、过期包或变更后的定义使用。默认激活入口关闭。

角色范围只包含原父点冷恢复、一次双分支观察、一次诊断快照往返及遥测／元数据。原冷工厂的`TRAIN_I/AT`名字在本服务中仅映射同臂的**恢复权限**，不授予学习；更新、另一组、生成、评分及训练输出入口拒绝。服务定义和预算整体按摘要／字段绑定，不能在运行时扩大。

文件审计精确声明代码／元数据／原父点及源码ZIP，训练只读树仅为原cache的train子树；没有开放val／heldout或旧评分读取。依赖库只读范围是明确Python环境目录，没有把整个工作区当作通用读取树。写入只限当前worker owned根；已发布文件不能重写、删除或重命名。e014等训练快照及其`.partial`名字均拒绝，只有`probe_roundtrip_...tar`可用于诊断；排他发布硬链接还要求同目录、正确partial配对、无dir-fd相对路径。网络、任意后代启动和越界写入拒绝。

依赖缓存路由在神经库导入前安装，复用原OwnedDependencyIO；新服务发布的元数据／遥测会封存为只读。遥测按当前stage／nonce／合同和worker身份发布，原owner时钟与内存／输出预算不重置，避免在逐块checkpoint写入时递归发布。**这是Python审计边界，不是OS沙盒；本轮没有认证所有native IO和Torch依赖导入。**

## 零更新API限额

`ZeroUpdateAPIs`接线规定：只允许恢复一个原优化器；仅在一次PAIR作用域内允许两次`autograd.grad`；一次ROUNDTRIP作用域允许一次诊断`torch.save`。`Tensor.backward`、`autograd.backward`及Optimizer／Adam的step拒绝。失败也消费该动作／调用额度，不能重新进入PAIR重试；退出恢复API绑定。

本轮只用非神经API facade验证这些限额；没有构造真实Adam或调用真实autograd／torch.save。它不是实测Torch兼容性或资源验收。

## 一次新的真实标准库进程fixture

`c010_antithetic_probe_transport_v1.py`新增当前owner→Windows launcher→实际Python worker的启动登记流程：新owned根、nonce、合同、注册ready标记、当前活worker鉴权和有界退出。公开研究transport及真实worker入口仍关闭；唯一当前可启动分支明确为CPU角色／IO fixture，合成输入最多64字节，不能借该路径带入模型或数据集。

本轮实际只执行**1次**这个新fixture，约1.453秒，父／子进程均无Torch，3个登记身份全部退出，无失败／清理错误、无重试。实际读取的是临时`synthetic_payload.npz`中的短文本，未作为NumPy或模型载荷解析。以下四项在真实子进程审计下均拒绝：未选输入、越界写入、参数更新权限、覆盖已发布文件。

随后收紧partial命名及删除／重命名保护，并加入下述最终源码CPU检查；没有重复真实进程场景。该fixture通过说明首次登记／审计路径能工作，不代表后来全部强化分支或真实研究worker已在OS上验收。

## 新增9项定向检查

[本轮新测试](../../tests/regression/test_c010_antithetic_probe_services_v1.py)9项一次通过，覆盖角色不能升级、错nonce／合同／创建时间／祖先／过期拒绝、train与元数据读取选择、partial／相对硬链接绕过拒绝、发布文件保护、一次优化器恢复／两次合成求导／一次合成保存及零step、失败消耗额度、零更新监视器仅改stage名字及SHA绑定，以及默认入口关闭和预算算术。

为新PROBE_I／PROBE_AT编译私有监视器时，只改上一轮监视函数的stage-name集合，回掩检查其余AST完全相同；原类未改。旧12项配对、单组10项、CPU学习11项及旧进程／观察套件均未重跑。合成API调用不计为真实VJP／优化器／保存。

## 准备好的模型验收合同

`c010_antithetic_zero_update_probe_v1.py`准备如下**尚未执行**的单次验收：

| 项目 | 固定范围 |
|---|---|
| 来源与顺序 | 两个新冷worker，I后AT，均恢复原E9／Adam1510；不沿I终点继续 |
| 数值范围 | 各用原第一epoch顺序的第一个128样本微批，完整九项、两分支、FP32；不扩来源／噪声研究 |
| 每worker | 2前向／2整网VJP／0裁剪／0step；清空诊断梯度后恢复BN／RNG并核对恢复态模型／Adam不变 |
| 保存 | 各1份明确命名的E9诊断快照，串行写入／CPU mmap回读及内容哈希对照，不是训练终点 |
| 总计 | **4前向／4整网VJP／0更新／0生成／0评分** |
| 时间提案 | 总1200秒：setup120、每worker420、publication120、cleanup120；不续时、不重试 |
| 资源提案 | 全树RSS16 GiB、CUDA分配10／保留11 GiB、总输出8 GiB、单快照3 GiB |

其中Adam身份按本设计恢复后的同一状态核对，LR仍为预定2e−5、步号1510；不能把这份诊断序列化称为与原checkpoint逐字节相同。验收针对新batch128图、第一分支缓冲提交和快照流式写入，不重复旧batch16八分支方差观察，也不声称覆盖真实Adam step临时峰值或动作质量。

已冻结40份源码、45个明确文件路径及train只读树，原权重内容没有重读／重哈希。模型、缓存、GPU峰值、真实API及序列化兼容性仍未实测，保护数值不等于当前资源预留或成功保证。

## 当前收束与下一步

新零更新角色／IO服务和登记实现已交付，标准库fixture及9项最终CPU检查通过。合同仍为`PREPARED_ZERO_UPDATE_ACCEPTANCE_NOT_ACTIVATED`；owner起点、截止、nonce、worker身份未发行，公开模型入口仍关闭，`ready_to_execute=false`。**真实研究worker的一次性激活／bootstrap桥尚未创建，不能将标准库fixture当成模型已验收。**

本轮准备到此收束，不再增加相同CPU或进程场景。下一只补这一次当前合同的独立激活桥，再按该4前向／4VJP／0更新边界验收新学习路径；不能顺带调用755×2训练、生成或评分，不读取封存输出。正式训练授权仍未取得，无后续运行队列。

证据：[实际标准库fixture及退出](../../logs/c010_antithetic_probe_services_CPU_20261107_v1/role_io_fixture_v1/fixture_result.json) · [9项新检查与最终源码绑定](../../logs/c010_antithetic_probe_services_CPU_20261107_v1/new_checks_v1.json) · [角色服务定义](../../logs/c010_antithetic_probe_services_CPU_20261107_v1/probe_definition_v1.json) · [未激活零更新合同](../../logs/c010_antithetic_probe_services_CPU_20261107_v1/zero_update_plan_v1.json) · [本轮交接](../../logs/c010_antithetic_probe_services_CPU_20261107_v1/completion_v1.json)
