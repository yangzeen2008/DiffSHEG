# C-010 结果与讨论 v63：Mel可行性诊断在源码身份门停止，冻结快照与工作区须分开

2026-11-09，续接[v62](2026-11-09-c010-results-discussion-draft-v62.md)的12条训练Mel支持/重叠诊断。**准备STOP，未启动研究worker，未取得任何cue覆盖或重叠数据。** 固定SSH主机密钥通过原connector校验，实际主机WIN-V3J7UIJ7742、administrator，未见本任务活动Python进程。随后本机源绑定门发现datasets/beat.py与冻结快照SHA不等，按预先冻结的“任一SHA不符即STOP、不修复/重试/换命名空间”规则停止。没有传输、创建远端研究目录或读取LMDB、HuBERT、权重、GT/动作数组。

这项失败是**源身份合同未成立**，不是cue失败或模型负结果。准备保守计时214.773391/300秒；研究和传输均0秒。300秒余额不形成下一准备额度。[STOP原件](../../logs/c010_train_mel_phase_feasibility_CPU_20261109_v1/preparation_STOP.json)。

## 新发现及适用范围修正

停止后只做已有源码文字/元数据比较，五个源码中三个与冻结快照相等，两个不等；均保留原件，没有覆盖工作区或冻结源码。

| 源码 | 冻结SHA | 当前工作区SHA | 结论 |
|---|---|---|---|
| datasets/beat.py | 8ae84367565e886f8c241bbbb9c533a8ebdc3c483ac0fa4eab6931ba832a1bad | 7fe05a4b132bc895cfe2e59298e95124f790abd1486aaa84339fa1c86315a2e8 | 实质文字差异，去除CRLF仍不等 |
| trainers/ddpm_beat_trainer.py | f1031670b05043a06773a84b680ae143ab99b00c5e247453418649f21f395524 | a58d9370c580130882f4293a4be5bc54e84622a332849433daf8c6c9705938a9 | 实质文字差异，去除CRLF仍不等 |
| models/transformer.py、datasets/extract_hubert.py、utils/hubert.py | 见v62源码身份清单 | 与各自冻结SHA相等 | 不扩大到其它源码/远端文件 |

[完整差异审计](../../logs/c010_train_mel_phase_feasibility_CPU_20261109_v1/source_mismatch_audit.json)。差异涉及共享audio helper、面部stats身份及只读eval等接线；没有据此推断用户改动时间、作者、错误或动作退化。**v62五源码相等的陈述仅指ZIP提取物与历史E102冻结SHA相等，不能理解成与当前工作区或当前远端源码相等。** 本轮没有重验远端源或真实缓存生产环境。

## 独立的源码范围分析

当前datasets/beat.py:821–823由内联Mel计算改为legacy_mel(aud,pose_frames=pose.shape[0])。当前utils/audio_conditioning.py的legacy_mel仍明确16k→18k重采样、18k/1200/128 Mel及裁到pose_frames；此外把FFT、padding、window、power、滤波归一化和resampler参数显式写出，并增加输入/有限值检查。只凭这些源码不能认证历史librosa默认值、库版本和数值环境相同，**不宣称旧缓存与重建结果逐位一致**，也没有新建或修补缓存。

当前Dataset:894–899仍从九字段pickle的第4项取得Mel并float32转换，:941–956仍在use_aud_feat=null且addHubert=true时给aud_feat=in_mel，另给pretrain_aud_feat。当前Trainer:1030、1045仍从这两个字段取条件。HuBERT resize helper仍是linear/align_corners=True。这是**静态字段路由相容性**，没有消除缓存生产历史或整个训练实现差异。[范围证书](../../logs/c010_train_mel_phase_feasibility_CPU_20261109_v1/source_scope_certificate.json)。

因此，v62的数学条件结论仍有效：如果C已经包含M，则确定性f(M)不增加Bayes信息；这个结论不依赖Dataset源文件逐字节相等。实际特征数值、窗口覆盖、有限网络可学习性和动作收益仍须另证。源SHA不同也不证明新语音信息、旧时间轴错误或FM抖动根因。

本次launch脚本把“冻结历史源码成员”绑定到了“当前工作区同名路径”，在比较后停止。诊断本身直接解码不可变缓存，本不调用Dataset/Trainer；**是否应绑定历史生产者、实际消费者，还是只绑定schema/缓存身份，必须在设计层明确论证，不能在失败后临时忽略不等SHA。** 本轮不修改失败脚本或申请新版本重跑。未执行候选代码只保留供审查，AST/CPU通路不算动作证据。

## 执行、成本与未知

本机仅协调、源码/元数据分析和写文档。初次只读身份查询在处理CLIXML stderr时遇到非UTF-8解码错误，未保存该次原始输出；该次原始字节保持UNKNOWN。随后只读查询显式指定UTF-8 stdout并保留原stdout/stderr，取得身份与本任务无活动进程见证；这是准备元数据查询，不是研究重跑。新本机launch PID/创建时间claim已保存，调用返回原生exit=1。没有远端worker/controller创建身份、Job或资源观测可宣称通过；候选中的限额实现尚未执行认证。

| 量 | 本轮实际值 |
|---|---|
| 准备保守wall | 214.773391秒，含只读身份查询；另有STOP后文档/源码范围分析，不继续准备 |
| 传输/远端研究 | 0秒/0秒 |
| LMDB记录、cue窗口/重叠对 | 0/0/0，原定12/12保持未测 |
| 模型前向、AD、优化器更新、动作生成 | 全部0 |
| 姿态、幅度、表情、协调、完整九项质量值 | 全部NOT_MEASURED，不能填0或通过 |
| 推理代价、训练代价的收益/退化 | 未测；只有准备成本，无动作质量收益声明 |

I/AT各755更新、v5三回退1115/1039/1268、六比较17340成本/30核心和H_P_DEFICIT_ONLY=false均保持。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags及IO11/observer UNKNOWN、32MiB/原连续180秒NOT_CERTIFIED、helper创建身份NOT_RECORDED保持。旧v41/v45 STOP、claim、raw null/unknown计数和所有SHA不改。

## 唯一下一

**ONE_FROZEN_CACHE_CONSUMER_BINDING_REVIEW**：只用现有源码/manifest/生产来源文字，给出历史生产者、不可变缓存与直接只读消费者三者各需何种身份见证的闭合判决，明确哪些缺失是实质来源未知，哪些是同名路径绑定错误。不得把本次STOP改为通过；不再实现、传输、读数组或创建新执行预算。只有新的直接来源证据与完整新合同才能重新论证数值诊断，不把剩余准备额度当续跑许可。[下一单元](../../logs/c010_train_mel_phase_feasibility_CPU_20261109_v1/next_single_unit.json)。

本轮减少了“冻结源码是否等同当前工作区”和“该差异是否推翻条件信息定理”的不确定性；未减少cue真实覆盖/重叠、自然度或协调的不确定性。[证据与发布入口](../../logs/c010_train_mel_phase_feasibility_CPU_20261109_v1/final_state.json)。
