# C-010 结果与讨论 v64：直接缓存消费者不要求当前生产源码同字节，UUID清单也不认证Mel内容

2026-11-09，完成[v63](2026-11-09-c010-results-discussion-draft-v63.md)唯一后续的历史生产者—缓存—消费者身份审查。**两个可证伪命题均被现有源码反驳：直接只读消费者必须要求当前Dataset/Trainer等于历史源码，false；现有UUID/cache manifest足以认证历史Mel内容，false。** 这是来源与估计对象的闭合判决，不是诊断运行准入。v63 STOP原件、候选源码、claim和剩余额度不改、不复用，不实现或发新版本重跑。

本轮只读已引用源码、manifest、已有协议/IO声明及来源工作台文字，进行标准库AST/JSON与文件SHA元数据核验。无LMDB、特征/动作/GT、权重载荷读取，无远端、模型、数值研究或新执行预算。

## 两种SHA要求不能混用

v63 launch.py:17–18把ZIP成员名拼到当前工作区，再要求当前路径SHA等于历史E102 source_hashes。这是发生STOP的真实门，不能事后改成通过。但候选diagnostic.py的显式导入、解析与计算路径是Python/psutil、NumPy、LMDB和pickle，直接读取九字段缓存；没有显式导入或调用Dataset/Trainer/模型。**当前生产源码不等不会沿这条未调用的函数路径改变已存Mel。** 这只反驳该特定必要条件，不给候选全部依赖、动态反序列化、IO、限额、退出或实现正确性认证。

历史生产者代码仍有作用：它给出第4字段为Mel等解释、原float32消费者语义和建库规则。其原件应绑定ZIP成员SHA，不能要求用户当前工作区回退成历史版本。若实际运行Dataset、重建特征或调用Trainer，则执行源码的身份、配置和环境又成为实质输入；本结论不适用于那种改后的估计对象。

| 要认证的对象 | 对应见证 | 本轮结论 |
|---|---|---|
| 历史生产者/配置/数值环境 | 当时执行源码与实参、依赖版本、输入输出关联 | ZIP/E102绑定存在；不是建库进程当时的完整执行见证 |
| 不可变缓存的具体内容 | 历史内容摘要或可验证commit/快照与当前记录的关联 | 当前审查的UUID、schema、count、stat不足以认证 |
| 新直接消费者 | 实际执行代码、依赖、数值策略、IO和生命周期 | 候选未执行，全面认证仍缺；无当前生产源码的必要调用边 |
| key到clip/原帧的语义 | 建库顺序/筛选/网格与记录来源关联 | 既有builder/log/grid范围保持；不冒充逐记录原始重建 |

[源与清单证书](../../logs/c010_cache_consumer_binding_review_JSON_20261109_v1/source_and_manifest_certificate.json)。

## 新的直接反证：cache_id是随机UUID

冻结datasets/beat.py的_motion_manifest_payload（292–310行）列出sample_count、split、长度、stride、统计与时间轴引用；_write_motion_manifest（313–330行）执行：

```python
payload = self._motion_manifest_payload(sample_count)
payload["cache_id"] = uuid.uuid4().hex
```

因此aca2e0b895c84e839f2f08754ceaf7d2是声明身份，**不是data.mdb或逐条Mel的内容寻址哈希**。当前motion manifest也没有data.mdb/逐记录payload摘要。既有E102 input_hashes绑定了train时间轴、motion/HuBERT manifest和面部stats等文件，没有data.mdb。时间轴manifest自身hash认证其JSON文字与交叉引用，不自动认证Mel payload或历史librosa执行。

这项结论限于本轮已审查的证据，不声称穷尽所有备份或收据。旧disabled_training_IO_manifest明确execution_enabled=false，且payload_bindings_are_reused_declarations_not_reread；它是范围声明，不能补成一次实际内容验证。没有跟随其数组、checkpoint或封存输出链接。

给出纯逻辑反例：两个记录存储拥有相同key集合、条目数、九字段schema及同一份manifest/UUID，其中一个记录的Mel换成不同的同形非负数组。基于清单/count的谓词仍相同，而f(M)可以改变。这里只构造“证据不能唯一决定payload”的可能世界，**没有操作真实数据，也不声称缓存损坏**。同理，size/mtime不变不是内容恒等证明；候选读取时新记的record SHA若没有历史expected SHA，只定义本次观察对象，不能追溯认证E9当时的Mel。[不可识别性证书](../../logs/c010_cache_consumer_binding_review_JSON_20261109_v1/logical_nonidentifiability_certificate.json)。

## 闭合判决与科学边界

未来若研究“当前读到这些记录的描述性质”，可把新读取的确切记录/数值策略绑定为估计对象，并明确历史来源未知。若研究“历史E9所见输入的性质或其抖动原因”，则需要更强的历史内容关联。这两种问题不能在准备失败后互换。因此，本轮既不把当前生产源码差异当作永久禁读理由，也不把清单一致当作历史数值等价；**不批准续跑v63或新数值批次，不再保留接口准备队列。** [三项命题判决](../../logs/c010_cache_consumer_binding_review_JSON_20261109_v1/hypotheses_and_verdict.json)。

v62的条件信息定理仍是条件命题：C已包含M且cue为f(M)时，Bayes信息不增加。它不依赖cache_id是内容哈希，也不证明这些当前记录等于历史记录、phase稳定、模型可学习或动作联合改善。

本轮收益是移除一个不必要的当前路径等同要求，同时识别真正缺失的payload/历史执行关联。代价为本地源码/元数据与文档时间，准备/传输/远端研究/训练新增均0；没有新的姿态、幅度、表情、协调、自然度、推理或训练质量收益/退化值。原九项、I/AT各755更新、v5回退1115/1039/1268、六比较17340成本/30核心、H_P_DEFICIT_ONLY=false及全部旧STOP/claim/SHA/raw null/unknown保持。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags和IO11/observer UNKNOWN、32MiB/原连续180秒NOT_CERTIFIED、旧helper创建身份NOT_RECORDED保持。

## 唯一下一：独立的事件phase边界反例

**ONE_SHARED_MEL_PHASE_SUPPORT_NONIDENTIFIABILITY_CERTIFICATE**：不依赖任何真实缓存，针对v62一次冻结的cue，在34帧、stride10的两个窗口中构造一个共享Mel逐帧相同的符号例子，检验“共享Mel相同必然推出共享phase有效范围相同”。严格使用原峰值/缺事件规则，不改物理帧、不补伪事件、不调阈值；逐帧给出有效范围和共同有效phase的相等/不同，区分定义边界效应与Mel提取边界效应。只做离散代数/手工推导，不执行数组、模型或远端，不创建数值预算。这可在缺少历史payload身份时独立推进机制筛选，不能替代真实覆盖率或动作质量。[冻结下一单元](../../logs/c010_cache_consumer_binding_review_JSON_20261109_v1/next_single_unit.json)。

本轮明确减少了SHA门是否必要与manifest究竟证明什么的不确定性；真实Mel覆盖、重叠一致性及FM根因仍未知。[证据与发布入口](../../logs/c010_cache_consumer_binding_review_JSON_20261109_v1/final_state.json)。
