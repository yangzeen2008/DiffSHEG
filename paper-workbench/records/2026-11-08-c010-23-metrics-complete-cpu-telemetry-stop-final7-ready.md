# 23指标包完成：CPU遥测准入STOP与剩余7＋JSON接续

本轮已真实执行CPU-only v3一次，session82834，controller34080/1794132702.6056523，原生退出1。13份候选动作指标已实际完成，加原十E9指标共23个完整packet；不是质量观测0，但完整30包联合判定及六个预注册对比尚未形成。不用部分指标择优或宣称联合改善。

## 直接原因：CPU帧被Tensor专用入口丢弃

远端owner在**66.29700000002049秒**发布STOP，stage直接错误为`Current worker resource telemetry stale`，worker stdout没有数值异常traceback。按现有scope，每个CPU角色启动/等待时父worker持续调用`Context.check`并发送序列、RSS及phase进度；但复用的`FullJob.read_telemetry`在`torch_allocator.status!='OBSERVED'`时直接返回None。CPU-only角色明确不导入Torch，分配器始终NOT_OBSERVED，所以真实CPU进度无法更新监督器的last_received，原60秒stale门最终触发。

这不是显存、RSS或数学质量门超额。owner实际观测tree RSS峰值**662601728字节**；不能把它扩写成OS瞬时硬隔离保证。正确修法是单独认证CPU RSS进度，保留CUDA未观察为null，而不是降低门、把GPU未观察伪造为0、导入Torch初始化CUDA，或关闭用户应用。

监督器已停止本轮角色：stage45身份、加owner/外层launcher/PowerShell wrapper，共48个远端创建身份独立核对全部退出，本地controller也退出；此轮native launch exit=1已观察，不沿用前一轮session36019的UNKNOWN。本轮worker被监督器强制停止，最终Python/NumPy状态无成功terminal见证，记UNKNOWN；此前全部neural UNKNOWN继续保持。

## 已完成证据保留，禁止重复13个producer

本任务当前30份capture、30组评分NPZ/metadata、23份完整指标JSON、风险index/summary/completion及44风险分片逐大小/SHA核对，读取总14,444,547字节，只有不透明NPZ原始字节及JSON，没有解码动作数组或重跑指标。

23份packet均为`OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS`，各自input_bundle_sha256与metadata_sha256匹配本次30个已完成评分输入。原`metric_only_result.json`未完成，因此不声称有完整30包manifest。原十E9是携入证据，13份候选是本次新增实际测量。上次在途且没有完整输出的producer与尚未启动者，仅作为七个缺项续接；旧部分输出、日志、STOP、claim及109研究源全部保留。

七个缺项被冻结为：

| case | track |
|---|---|
| val_chain_03000_seed_1234 | B_four |
| val_chain_03000_seed_4321 | A_nine、B_four |
| val_chain_04000_seed_1234 | A_nine、B_four |
| val_chain_04000_seed_4321 | A_nine、B_four |

全部神经工作早已完成：两臂各30认证更新，新增生成16000及携入E9生成8000；新增风险512及携入E9风险256；完整11136行已持久化。原raw whole24512＋明确携入E9风险256＝比较24768，原24512/768/STOP及phase_RNG_restored=null不改。没有重训、重生成、重跑风险或解码数组的必要。

## 累计预算与接续边界

本轮owner后，研究累计2013.1410000001779，评价1748.2510000001294。独立退出探针保守扣1秒；当前全部输入/23指标读回实际**4.7970000000000255秒**；时间戳元数据观察再保守扣2秒。最终：

- 研究累计 **2020.938000000178 /7200**，余 **5179.061999999822**；
- 评价累计 **1756.0480000001294 /4200**，余 **2443.9519999998706**；
- SETUP余 **34.895853212274574**、只复制阶段余 **379.06199999985654**、风险仅复制余 **227.7499999999385**、评分输入仅复制余 **45.905999999979485**、共享评分余 **825.9059999999795**秒；
- 材料/传输累计 **630.9781792116646 /900**，新小文件传输继续累加。

这些是原实际/保守扣除后的余额，没有新授7200、4200、900或阶段时钟。所有旧新family/partial合计32GiB及原RSS16GiB、CUDA10/11GiB、更严评价子限、清理门保持。CPU来源没有CUDA观察，不意味着原限额扩张。

## 完整v4交付：只补7个producer与原JSON

新增四源、原109不变，共113绑定。新正式根`logs/c010_matched_exposure_last_real_LAN_20261108_once_v4`，本失败轮没有创建远端root/claim或第二次研究激活。

CPU专用Job核对当前PID/nonce、实际RSS样本、no-Torch状态、phase/child绝对deadline及原60秒freshness；返回CUDA=null，明确NOT_OBSERVED_NOT_ZERO。新专用监督器仅替换原Tensor分配器准入循环，原whole-tree RSS、累计时间、60秒stale、family容量、STOP和创建身份退出逻辑逐AST掩码保持。Tensor角色的原监督器完全不改。

当前30个评分输入与23份指标通过新all30门后按原字节复用，13个候选packet逐input/metadata SHA复核，只对七缺项发起原physical_scorer，再运行一次原JSON消费者。新input的label_provider_calls=0，原十次组装单列为携入；动作数组不解码。风险44分片及既有summary/completion直接按SHA复制，index只重定位路径，不重复风险汇总数学或前向。

原20个候选指标覆盖门中，13个已认证packet只作为逻辑覆盖，明确不填入新角色的PID/自然退出列表。新角色实际必须只有**7个物理producer＋1个JSON＝8份自然退出回执**；30套完整数据、原五核心、每比较2890成本与六个signed own-minus-other对比不变，不变成短面板。

定向13项标准库控制原生0、创建身份退出：真实CPU RSS的原丢帧复现/新帧接收且CUDA null，stale60/错nonce/Torch存在/RSS观察错误拒绝，监督AST保护，30假不透明评分输入/23假packet导入而不伪造PID，仅七缺项＋JSON dispatch，原评分numerical code不变，来源/累计时钟正反例，无Torch/NumPy或正式root。没有重跑旧套件或把假文件当动作质量。PowerShell仅解析0/身份退出。

启动前另核对监督器handoff接口，发现CPU数值body的raw result没有重复携带worker/family。新Job仅把已由原completion header认证的当前registration/family转送给监督器，不改raw数值包；精确合成接口控制通过。未激活draft source和四份旧manifest逐字节另存`unactivated_owner_before_identity_handoff.py`及`before_identity_review_*`，再更新同一个尚未激活候选的绑定；不是新试验或改旧109源。

## 唯一下一步

先读`logs/c010_matched_exposure_last_CPU_20261108_v4/preparation.json`、`admission_result.json`、`definition.json`。下一独立研究轮直接一次执行：

`.venv\Scripts\python.exe -B -X utf8 tools\lan-training-setup\Continue-Matched-Exposure-Last-CPU-Metrics-v4.py`

若该新claim/session已存在只续接，不重复启动；不再运行任何旧Continue/Run、模型、训练、生成、风险或已完成13个producer。仅四新源、六小控制JSON及launch脚本转传，不重装、大迁移或询问人工口令。

完成后只认证新CPU角色自己的Python/NumPy状态及8个新CPU自然退出；原13指标来源、此前强停CPU与所有neural未知永久保留，不补成整段runtime admission。再核对E9/两个端点SHA和全部新创建身份退出，汇总完整15核心/8670成本/风险及六项原始对比。所有收益退化都保留；NO_GO是科学负结果，不修门、加训或改默认推理。自然度NOT_MEASURED、协调NOT_ESTABLISHED，主要根因尚未唯一识别。

本轮实际增加13套候选动作测量、确认七缺项及资源停止直接原因；最终联合质量和曝光因果方向尚待完整面板，未作中途结论。
