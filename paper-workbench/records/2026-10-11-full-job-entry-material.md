# 完整采样的分组材料入口与真实条件 bank 接入

日期：2026-10-11。记录 R-2026-10-11-031，实验 E-189，决策 D-142。

E189完成本地CPU材料接入：权重原始输入、小件入口闭包与新输出分别计量；固定16件真实材料在逐块预算观察下两次SHA/原inode复验，真实已知train条件bank通过严格NPZ/NPY预检、原card关联与完整物理数值审计。CPU单次入口协议已实现；真实GPU capability、原生父子交接与reference issuer尚未接通。

本轮与论文的关系是统一25/50步自身历史对照的输入：四位说话人、每人16窗，准确固定相同Mel/HuBERT/说话人条件和物理GT。后续才能把纯模型输出的质量与成本差异归因于采样步数。本轮没有生成动作，不能支持新质量、加速或梯度等价结论。滑动窗口有重叠，四条已知train链不构成独立盲验证。

| 核验 | 实际结果 |
|---|---|
| 新CPU异常控制 | 102/102通过，full_material_v2:31, material_adapter_v1:37, job_admission_v3:34；0失败/错误/跳过 |
| 冻结CPU准备源 | 93件；旧E188原件保持；未声称完整GPU/原生依赖闭包 |
| 真实原材料 | 16件，每次1,894,986,768B，完整2次3,789,973,536B；另有bank/card窄读33,268,968B（4次）；1MiB分块前后观察 |
| checkpoint | 1,878,148,394B；两次原字节SHA/原inode核验，未反序列化或验证当前encoder |
| 真实条件bank | 16字段，4说话人×16窗；解码数组22,682,880B |
| 动作/音频关联 | 60邻接动作对×24帧bitwise重叠，184唯一GT帧；60邻接音频对按15fps floor样本偏移bitwise重叠 |
| 物理GT还原 | 最大SO(3)误差4.23526338723e-06度≤1e-4；面部最大绝对误差3.61287404438e-08≤1e-6；完整audit与原card一致 |
| CPU观察 | 3.172000s，8120次观察，最高当前进程RSS 103,325,696B |
| 历史保留 | 5634路径/291,491,418B原SHA未变；论文正文88504B原SHA未变 |

三个新入口分别是`development_sampling_full_material_v2`、`development_sampling_material_adapter_v1`与`development_sampling_job_admission_v3`。新raw reader保留独立checkpoint≤2GiB/其它15件合计≤32MiB；入口源码/proof/seal小件独立≤32MiB；输出仍≤32MiB含256KiB父seal预留。narrow读只接受bank/card/9个材料源码，拒绝checkpoint以免制造额外完整权重读取。完整两次raw读之外的bank/card窄读与decoder原字节读单独计数。

adapter由同一canonical模块实例中的live材料token进入，先拒绝伪造/跨registry/JSON token，再读取原bank/card并hash-bound编译物理validator原源码。16个固定数值成员允许有界STORED/DEFLATED，拒绝对象pickle、错误dtype/shape、重复/额外字段、错序/重叠/GT和原inode替换。解码数组以immutable bytes backing返回。CPU token与预算回调均不能签发真实执行权限；已安装NumPy版本/path观察也不代表其完整二进制依赖闭包。

job v3在私有CPU控制中检查三个受限文件组、九处源码与材料原身份交集、固定fresh namespace、原300秒UTC freshness、不同nonce的独立900秒owner、首次UTC/tick floor及原inode/SHA；单次消费先标记consumed，再完整复验。大checkpoint metadata不再误入32MiB小件闭包。六phase文件仍是候选元数据，不具原生证据权威；本轮没有创建fresh现场GPU证明，也未消费真实entry。

CPU budget observer用monotonic和psutil观察当前进程RSS，守护材料/bank操作。它不发原生QPC、不开Windows Job，不是OS硬RSS上限；事后历史raw复核和文档发布不在该payload观察区间。未来实际任务仍需原生900秒/10000calls/2GiB CUDA/8GiB树RSS观察/32MiB新导出，不续旧owner或E184的300秒TTL。

原E186拒绝和E187 STOP后的包装器序列化失败、E188元数据发布失败均原样保留；本轮不自动原生/GPU重试。真实模型调用/GPU启动/完整reference/timing/新梯度均0，optimizer更新0，sealed holdout未读，默认推理未变。质量`NOT_EVALUATED`，formal margin `NOT_SET`，旧VJP科学`FAIL`与完整梯度`0/2`不变，训练`NO_GO`且未授权。

下一项是实现fresh固定namespace的具体parent/worker capability与原Job/QPC交接，接新actual Monitor/backend、六项现场proof/finalseal和独立真实reference issuer，随后准备一次有界完整50参考任务。不能以CPU候选token、旧TTL或fixture reference替代。

证据：[协议](../../logs/e189_full_job_entry_material_20261011/protocol_v1.json)、[CPU控制](../../logs/e189_full_job_entry_material_20261011/cpu_controls_receipt_v1.json)、[真实材料与bank收据](../../logs/e189_full_job_entry_material_20261011/real_bank_cpu_receipt_v1.json)、[独立源码与收据复核](../../logs/e189_full_job_entry_material_20261011/source_independent_review_v1.json)。上一轮：[E188原记录](2026-10-11-full-material-reference-files.md)。
