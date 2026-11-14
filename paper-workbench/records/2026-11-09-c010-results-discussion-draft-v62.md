# C-010 结果与讨论 v62：不改物理时钟的Mel事件phase条件可定义，但不增加既有Bayes信息

2026-11-09，完成[v61](2026-11-09-c010-results-discussion-draft-v61.md)冻结的条件信息/识别筛查。**H_NEW_BAYES_INFORMATION=false：若phase仅由当前模型已经可见的同一窗口Mel确定计算，它不增加条件目标信息。** 这不排除有限网络从显式非线性表示获益；那应检验为条件表示/学习策略效应，不能叫作新语音信息或当前FM主要根因证书。

本轮把一个不改帧时钟、不依赖GT事件的cue精确定义下来，并冻结后续12条训练输入的覆盖/重叠可行性诊断。**本轮没有计算任何cue数组、读取LMDB/特征载荷、训练、模型前向、GT/动作评分或远端任务；也没有激活新数值预算。** 原九项及完整质量/成本门不变。

## 冻结的真实输入链

核验原source_snapshot.zip SHA 666dc56a75c83715064a0f8689ce1aedc077242382faa8f3a58e984c2693b608，按需只提取五个源码成员文字。它们全部与既有E102协议的frozen source hashes相等；另核对当前train的motion/HuBERT/时间轴三manifest身份。[源码身份](../../logs/c010_unwarped_event_phase_information_JSON_20261109_v1/source_identity_verification.json)、[条件小清单身份](../../logs/c010_unwarped_event_phase_information_JSON_20261109_v1/condition_metadata_identity.json)。没有执行Dataset或HuBERT，也不读取封存科学输出。

实际配置为34帧、15fps、audio_dim128、use_aud_feat=null、addHubert=true、encode_hubert=true、remove_audio=false。关键路径为：

| 冻结源码位置 | 当前条件范围 |
|---|---|
| datasets/beat.py:710、728–735 | 从16k波形按floor规则取34帧窗口；长度36266 samples，stride10。 |
| datasets/beat.py:764–769 | **先把16k重采样到18k**，再用sr18000、hop1200、128个Mel bin，裁到pose长度。因此不能只看到sr18000便诊断错位；本轮没有重开旧时间轴修复。 |
| datasets/beat.py:873–902 | raw waveform作为audio字段另返；本配置aud_feat取in_mel，pretrain_aud_feat取HuBERT，并线性插值到34帧、align_corners=True。 |
| trainers/ddpm_beat_trainer.py:1076–1106 | 选择aud_feat作为audio_emb，HuBERT进add_cond；这条模型调用没有选择raw audio字段。 |
| models/transformer.py:748–761、445–453、522–528 | 共享audio先于motion split；原Mel与audio hidden拼接，E/G内部另有HuBERT Conv/BN。不能把固定外部audio路径说成当前自由动作泄漏。 |

当前train cache ID aca2e0b895c84e839f2f08754ceaf7d2，38468窗，HuBERT v3绑定同一motion cache。源码ZIP含旧datasets/extract_hubert.py，却没有build_hubert_cache.py；**不能仅凭旧extractor代码给当前HuBERT历史生产过程补全精确感受野或时间中心见证**。manifest也没有认证这项。本候选从既有Mel计算，因而无需靠重提HuBERT解除这个未知。[源链证书](../../logs/c010_unwarped_event_phase_information_JSON_20261109_v1/condition_source_certificate.json)。

排重沿用[信息范围判决](2026-11-09-c010-information-aperture-design-verdict.md)、[缓存来源](2026-11-09-c010-actual-window-selection-provenance.md)和[记忆增量设计](2026-11-09-c010-recording-memory-increment-design-review.md)。旧音频格点、窗口曝光phase、BN或更长history路线不因本cue重开。历史sync_v1缓存ID不替代当前principal_v4；没有读那些旧数组或重跑已有回归器。

## 一次冻结的cue定义

本候选称为**Mel-novelty bracket phase v1**，不是已认证的发音重音/人类gesture beat标签。只允许原可见M∈R^(34×128)，不读原波形、窗外音频、motion/face、情绪或GT事件：

```text
L_tm = log(1+M_tm)
s_0 = 0
s_t = mean_m max(L_tm−L_(t−1)m,0)，t=1,…,33
```

M必须有限且非负。b∈{1,…,32}满足s_b>s_(b−1)、s_b≥s_(b+1)、s_b>0时记为候选事件；不调threshold、不补伪事件。若连续事件b_i≤t<b_(i+1)，则：

```text
φ_t = (t−b_i)/(b_(i+1)−b_i)
f_t = (sin(2πφ_t),cos(2πφ_t),1)
```

其它帧，包含最后一个尚无后事件的端点，输出(0,0,0)。少于两个事件时全窗valid=0，必须保留这个结果，不能补成匀速节拍或挑掉窗口。[完整冻结定义](../../logs/c010_unwarped_event_phase_information_JSON_20261109_v1/cue_definition_freeze.json)。

它保持原34个物理帧、target、source noise和九项，不做v58输出warp。它使用窗口内后事件，所以只主张与现有完整34帧C相同的可见范围；不是零延迟在线条件，也不保证跨窗口具有同一个全局phase。窗口边缘可能缺前/后事件，Mel自身又是按窗提取；实际覆盖率与重叠一致性尚未测量。

计算量为固定O(34×128+34)的确定性处理，但未来若增加投影分支，参数、梯度、内存、传输和重复求解器调用策略都须计费；本轮没有计时或免费推理声明。该算法也不把音频强度等同于动作幅度。

## 信息等价与有限模型效应

令C包含原可见Mel及HuBERT、人物等已有条件，X为相应分支桥状态与已有历史。f(M)是C的可测函数，所以：

```text
σ(X,C,f(M)) = σ(X,C)
P(Y | X,C,f(M)) = P(Y | X,C)
```

因此，在相同输出/目标/完整九项loss和任意可测决策的范围内，Bayes可达风险不变；不需要只限MSE或把目标改成条件均值。这个结论在各分支已能看到M的条件下使用，不把G-only、跨模态或prefix隐藏状态的信息范围混为一谈。

有限网络可能难以从M内部实现该非线性，显式cue也可能绕过某一内部压缩，改变可学习函数类、优化或泛化。**信息等价不等于有限参数、初始化或更新轨迹等价。** 同参数量不能自动认证有效容量相同，不能以单次训练差异把效果唯一归于“更懂节奏”。[信息与容量证书](../../logs/c010_unwarped_event_phase_information_JSON_20261109_v1/information_and_capacity_certificate.json)。

若改从raw waveform、整录制onset或窗外事件构cue，f未必是当前C的函数；就必须按额外音频细节/支撑重新分类，不能同时声称信息完全保持。模型没有直接用raw字段，不代表它与Mel/HuBERT统计独立或当前音频确实丢了关键事件；这些都未测量。

## 匹配对照的明确范围

一个候选模型比较可采用相同形状的三维cue分支与相同投影/更新策略，残差投影以零输出初始化，使**实数前向代数**初始等于baseline；实际数值身份仍需未来验证。比较aligned f(M)与独立随机循环位移的f(M)，可保持同窗cue向量多重集、数量与形状，位移不作为模型条件，并用独立随机性避免触碰原source-noise RNG。固定已知位移可能被模型直接学回，不能当充分sham。

但这估计的仍是指定输入策略、学习难度及归纳偏好的总效应。zero/validity-only臂只能称容量使用或cue成分控制，不是同有效函数类证书。全原九项、样本/更新曝光、源draw、优化器、物理时钟、pose/局部整段幅度/E/协调/手部与全部代价必须保留。

**本页没有选择模型比较的训练样本数、更新数或预算，不是可执行训练合同。当前直接注入旧权重或开训不准入。** 可先做一个更小且不训练的输入可行性检查，避免把缺事件/边界不稳定的cue先接进模型。[匹配设计与决定](../../logs/c010_unwarped_event_phase_information_JSON_20261109_v1/matched_design_and_decision.json)。

## 唯一下一：12条训练输入的有界可行性诊断

依据冻结[468片网格CSV](../../logs/c010_window_selection_provenance_JSON_20261109_v1/all_468_clip_grid_counts.csv)，在每个人物的首个合法train clip取前三个原窗，**选择没有看Mel或任何质量值**：

| 人物/clip | 固定cache keys |
|---|---|
| Wayne，1_wayne_0_100_100 | 0、1、2 |
| Scott，2_scott_0_100_100 | 8980、8981、8982 |
| Solomon，3_solomon_0_100_100 | 17833、17834、17835 |
| Lawrence，4_lawrence_0_100_100 | 27904、27905、27906 |

每clip局部起点0/10/20、各34帧，联合54帧。四clip共216个原录制帧支持；重叠窗不是独立样本，同名后缀也不认证脚本/会话独立。索引来源仍是builder/log/grid合同，不冒充重新从原始录制复核。[样本冻结](../../logs/c010_unwarped_event_phase_information_JSON_20261109_v1/next_diagnostic_sample_freeze.json)。

下一单元仅做一次12窗cue与每clip三对重叠（24、24、14帧，共12对）的覆盖/一致性诊断。预定H_overlap_strict要求共享物理帧的validity及共同有效phase相同；实际报告全部精确/数值差异，不调定义、阈值或样本追求通过。identity自比作实现控制；少于两事件、无共同valid及raw null/unknown原样保存。结果只说明这个输入特征的支持与窗口依赖，不是运动/自然度/协调改善。

需要诚实计入读取范围：原LMDB pickle反序列化会构造整条九字段记录，可能含pose、AA、audio、face等数组，**不能称为只读12个Mel数组**。只允许Mel进入cue计算，其它字段仅做schema/shape/id来源检查，不读val/test、封存输出、HuBERT或权重，不算任何GT动作质量。

新独立上限预先冻结但尚未激活：准备300秒、传输60秒、远端连续研究120秒，三者分别计时；1 CPU thread、RSS≤1GiB、输出≤4MiB、0 GPU/模型/AD/更新，且必须采用这些限制与原授权上限中更严格者。仅192.168.50.158，固定身份/主机密钥重验；任一SHA/cache/schema/非有限值/资源/时间/STOP/claim/命名空间不符即STOP，不修数据或换版本重试。准备、只读IO、一次运行与创建身份/原生退出/恢复核验应在同一工作单元闭包，不拆为增长的接口队列。[完整冻结单元](../../logs/c010_unwarped_event_phase_information_JSON_20261109_v1/next_single_unit.json)。

本轮减少了真实输入链、cue是否增加信息、是否引入未来窗外证据及哪些对照可解释这四项不确定性；cue真实覆盖/重复窗口稳定性、有限模型收益与全部质量代价仍未知。I/AT各755更新、v5三比较1115/1039/1268回退、六比较17340成本/30核心、全部STOP及H_P_DEFICIT_ONLY=false保持。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags及IO11/observer UNKNOWN、32MiB/原连续180s NOT_CERTIFIED、helper创建身份NOT_RECORDED，v41/v45准备STOP与旧余额均不改。[证据与发布入口](../../logs/c010_unwarped_event_phase_information_JSON_20261109_v1/final_state.json)。
