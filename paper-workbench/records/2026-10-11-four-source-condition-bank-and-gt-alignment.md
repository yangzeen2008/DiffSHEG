# 四来源条件输入包与真实动作对齐

记录：`R-2026-10-11-017`；实验：`E-175`；决策：`D-128`；主张：`C-036`。地点：本地CPU。

四个E174元数据提名已完成输入内容核验，64条训练缓存和64个已有HuBERT特征被封存为一份条件输入包。它用于下一次“50步减为25步后，连续动作质量和采样耗时如何变化”的开发对照；本轮没有生成新动画、加载模型权重、调用学习编码器、进行优化器更新或GPU计算。

## 实际完成

| 来源 | speaker | 缓存索引（含两端） | 原片总窗口 | 所选窗口数 |
|---|---|---|---|---|
| Wayne114：1_wayne_0_114_114 | 0 | 1201–1216 | 81 | 16 |
| Scott104：2_scott_0_104_104 | 1 | 9314–9329 | 87 | 16 |
| Solomon81：3_solomon_0_81_81 | 2 | 27231–27246 | 99 | 16 |
| Lawrence87：4_lawrence_0_87_87 | 3 | 38343–38358 | 135 | 16 |

提名与顺序沿用E174，不根据新输出选片、不替换来源。每片在15fps对齐源时间轴上的可见支持为[100,284)，184帧；未来冷启动链提交[100,280)，180帧。首窗提交30帧，之后15窗各提交10帧；四片不能拼成一条连续链，窗口与种子也不是独立来源样本。

新reader只读64个指定LMDB键，未实例化BeatDataset、重建缓存或读取任何预测归档。记录原始9字段类型与每条原始payload SHA，再按既有loader契约转连续值float32、speaker int32。原AA/face为float64、audio/mel为float32、speaker为int64；已归一化目标不重复归一化。64个HuBERT文件实际均为float32(113,1024)，在CPU复用现有linear/align_corners=True插值为34帧，不重新运行学习编码器。Mel与HuBERT独立按窗口产生，不强制它们的相邻重叠特征相等。

实际绑定92份输入、11份reader/核心/监督器与规范源码。输入包含16个数组字段，共22,682,880原始数组字节；压缩NPZ为16,433,451字节，SHA256为`8878e5760399a9fafd7120bc8409054acf8171f9fe45ae5e75267cfc42703b67`。包含64窗口条件、184帧真实动作与共享统计，不含新50步参考、25步输出或任何预测数组。

## 对齐与内容证据

| 核验 | 实际结果 | 预设身份门 |
|---|---|---|
| 相邻目标24帧及184帧拼接 | bitwise一致 | 严格相等 |
| 缓存音频与原16kHz单声道波形64个裁剪 | 最大绝对差0 | ≤1e-7 |
| 相邻音频重叠 | bitwise一致 | 按整数floor源起点，hop为10666或10667，不能固定hop |
| 47关节物理SO(3)旋转 | 最大误差4.2352633872271685e-6度 | ≤1e-4度 |
| 51表情系数物理GT | 最大绝对误差3.6128740443786e-8 | ≤1e-6 |

BVH从原228列按canonical141通道读取，按snap后的120fps取`rint(frame15/15*source_fps)`原帧，不能把100号对齐帧当作100号原BVH帧。表情由原JSON真实timestamps插值到15fps；音频起点为`floor((100+10*wi)*16000/15)`。归一化AA保留0.01标准差下限，face不加新下限或裁剪。上述容差用于输入身份和物理对齐，**不是25/50步质量非劣容忍界限**。

旧motion manifest缺少保存时的facial stats身份，本轮没有补写或追认旧manifest。新包绑定当前mean/std文件，并证明所选64条能在这些统计下还原到原始51系数GT；不能据此声称完整38,468窗旧缓存写入时的表情统计来源已证实。LMDB采用稳定文件stat、冻结manifest、同一只读transaction和64条payload摘要；未计算整份9.77GB数据库的SHA，不能称整库字节身份核验。

## 资源和复核

先行73项合成控制全部通过：17项输入核心、39项独立reader范围/异常数据、17项真实小CPU进程监督控制。包括错误dtype/NaN/speaker/跨片支持、恶意或尾随pickle、错误源帧率/脸时间轴、独占发布、墙钟/RSS/导出停止、所属后代清理、PID创建时间保护和无关进程保护；合成控制数量不等于科学样本数。

唯一实际CPU准备7.828秒，父监督观测所属树峰值RSS678,952,960字节（647.5MiB），低于60秒/1GiB/32MiB限制；最终总编码导出16,639,431字节。Windows suspended Job包含4个实际所属PID身份并确认全部退出、Job为空。RSS是父进程轮询观测与停止控制，不是OS硬分配上限。默认CLI只校验元数据、无NumPy/Torch/LMDB导入、无内容解码和输出；实际worker导入Torch仅用于CPU插值，datasets包初始化的额外库导入不实例化dataset/模型。实际worker stderr保留MMCV版本提示，没有执行错误。

独立复读审核已通过：额外15项独立oracle合成控制通过，唯一真实复读3.062秒、所属树峰值465,719,296字节（约444.1MiB）、清理确认。直接核对64条LMDB原值和64个特征，共5,245,632个数组元素bitwise一致；另一种拼接表达式核对141,312个元素，相邻目标重叠核对276,480个元素。原始物理来源采用独立四元数和标量插值复算，不导入生产reader/验证核心来产生expected。元素、重叠窗口及控制项数量不是独立科学样本数。完整raw stdout/stderr、监督终态、源码绑定、输入前后身份和审阅凭据保留；CPU输入就绪与科学质量结论分开。

保留执行前行政问题：context helper v1把旧final的binding map误当list，在baseline出版前停止；v2仅修正map/list规范化后冻结3,695旧保护路径。监督夹具首次import缺psutil，未启动child；仅在仓库.venv补psutil7.2.2后17项控制通过，安装原始日志和版本快照保留。独立复核夹具v1遇到NumPy私有模块属性兼容问题，在读取真实内容前停止；保留原日志，修正复核helper后v2的15项控制通过。它们不是模型运行失败或真实内容准备重试；生产提取仅1次，独立真实复读也仅1次。

## 下一项与论文范围

现在可把四个来源的**CPU输入准备**标为完成。四片仍来自原训练集且已有GT开发审计；完整历史消费与独立录制会话未知，不恢复未检查、未训练、盲验证或heldout资格。没有新动作质量、自然度、泛化或采样加速结论，25步仍是待继续验证的效率候选，VJP支线科学FAIL/完整0/2与训练NO-GO保持。

前瞻v4只接入已核验CPU输入与内容身份，GPU study的execution_ready仍false。下一项先在CPU给出有依据的预先质量判据，并准备绑定此新包的参考/对照执行入口；当前GPU设备、所属停止/成本门、两种子完整50步参考链仍缺。`6600+8×8500=74600`仍是9个未来作业的算术，尚未派发，不自动扩预算或长训。

证据：

- [前一轮来源登记与范围修订](2026-10-11-development-source-registry-and-nominations.md)
- [冻结协议](../../logs/e175_development_condition_bank_20261011/protocol_v1.json)
- [输入NPZ](../../bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/inputs.npz)与[内容卡](../../bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/data_card.json)、[完成封存](../../bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/completion.json)
- [唯一实际入口](../../logs/e175_development_condition_bank_20261011/actual_cpu_entry_receipt_v1.json)与[所属监督终态](../../bvh_output/root_motion_validation/development_condition_bank_cpu_v1/supervisor_receipt.json)
- [独立内容复核](../../logs/e175_development_condition_bank_20261011/independent_review_run_v1/independent_bank_content_review.json)、[独立资源关联复核](../../logs/e175_development_condition_bank_20261011/actual_entry_resource_review_v1.json)
- [独立15项控制及唯一真实复读凭据](../../logs/e175_development_condition_bank_20261011/independent_bank_content_review_capture_v1.json)
- [核心17项](../../logs/e175_development_condition_bank_20261011/core_controls_receipt_v1.json)、[reader39项](../../logs/e175_development_condition_bank_20261011/source_scope_review_v1.json)、[监督17项](../../logs/e175_development_condition_bank_20261011/supervisor_controls_receipt_v1.json)
- [前瞻v4（GPU未就绪）](../../logs/e175_development_condition_bank_20261011/prospective_sampling_study_v4.json)
