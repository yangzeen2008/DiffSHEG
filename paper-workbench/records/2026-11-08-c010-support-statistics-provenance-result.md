# C-010 小统计文件不能认证当前端点假说的退化支持

2026-11-08。完成[正确场末步参考](2026-11-08-c010-source-matched-terminal-rule-reference.md)后的统计来源判别。本单元不只停在准备：已核对冻结消费者、当前生成器、保存字段和迁移清单，并给出精确标量碰撞反例。**现有小统计与身份清单没有补上原始零方差/微小正方差的区分证据，故不启动远端数组读取，不扩缓存扫描。** 真实退化支持保持UNKNOWN，端点修法未准入。

## 一、两种处理必须分开

当前preprocess_beat.py的welford_finalize先计算样本标准差，再执行：

    std = sqrt(M2 / max(count-1,1))
    std[std < 1e-5] = 1.0
    return mean.astype(float32), std.astype(float32)

compute_stats的pose、facial、axis-angle三支均调用该函数，六个np.save保存三组mean/std；没有保存原始M2、每轴替换标记或原始std。以下是这份当前源码的机制事实，**不是已认证的E9统计生成历史**。

另一方面，原冻结datasets/beat.py消费者在当前缓存合同下使用maximum(axis_std,.01)，normalize_pose也使用此下限；utils/cache_versions.py明确MOTION_STD_FLOOR=.01。消费者下限与生成器“低于1e−5置1”不是同一操作，前者不能恢复后者已丢失的信息。

消费者注释曾提到某些近静态轴的数量和旧std值，但注释不是当前文件测量，也不在本轮据此报告轴数或方差。表情统计进入的是原系数归一化/时序损失，不能用轴角的.01下限替代其处理。

## 二、精确碰撞：保存为1不等于原始零方差

固定count=2、mean=0，用可行对称标量行±s/sqrt(2)构造样本标准差s；M2=s²。

| 原始样本std s | M2 | 当前规则保存的std |
|---:|---:|---:|
| 0 | 0 | 1 |
| 1/1000000 | 1/10¹² | 1 |
| 1 | 1 | 1 |

三种原始数据可得到相同保存mean/std。零、极小正数和真正单位标准差不可由这个保存值逆推；float32的1仍完全相同。消费者再作maximum(std,.01)后依然都是1。

这是标准库精确分数反例，不抽取真实数据，也没有用原阈值另造“退化”分类门。新读取unit轴个数不能恢复每个unit轴的原始M2。

## 三、原清单证明的是身份，没有原始方差来源证书

已补传的合法8个sidecar共420971字节，现有迁移清单中是：axis-angle mean/std及其JSON、temporal_alignment_manifest、bvh_rot mean/std、facial52 mean/std。本轮没有语义读取任何npy。

两份JSON按原迁移SHA核对后只作元数据解析：

* axis_angle_stats_manifest仅有坐标约定及两份npy哈希，没有raw M2/count、替换mask、原始std或producer SHA。
* temporal_alignment_manifest记录时间线、片段/裁剪等合同，不是方差证书；不能把其clip_count当每轴统计样本数或原始方差信息。

原冻结rotation_contract验证约定和保存文件字节身份，其语义没有扩展到“每个1由何而来”。原source_snapshot.zip及protocol的source_hashes均不含preprocess_beat.py。因此当前生成器虽然明确展示信息损失机制，也不能据它断言确切E9文件是在何版本、何数据范围下这样生成的。现有SHA身份d11dd16…继续保持，**哈希一致不等于原始统计语义已恢复**。

当前源、冻结消费者及函数行号/AST、8文件迁移元数据见[source_provenance.json](../../logs/c010_support_statistics_provenance_CPU_20261108_v1/source_provenance.json)。未把当前producer未经历史绑定的事实隐藏起来，也未覆盖或重算任何原统计。

## 四、为何不发远端CPU读取

本单元要寻找能与端点反例对应的原始零/微小方差支持证据，而不是重新描述保存文件的尺度。没有已绑定的原始M2、替换标记或生成历史；读取保存unit值不能解决该歧义。

非unit数值可能描述部分尺度，但既不能恢复歧义unit轴，也不能由正全局方差证明给定完整C后的分布满秩。本轮不借此制造一个统计计数里程碑，未读取这些数值，也不声称实际unit/零/小正数的数量。

因此结果为 **COMPLETE_SMALL_STATISTICS_RAW_VARIANCE_UNIDENTIFIED_NO_REMOTE_READBACK**，不是软件错误或GPU资源等待。没有远端root/owner/claim、SSH或研究进程；预留的90/60秒非神经上限未消费且本支线收束，不结转为新预算。不重复查相同sidecar、硬件或网络，不扩为LMDB/动作/音频扫描。

解除该信息缺口至少需要具体且合法的新证据，例如绑定原数据范围及生产版本的未加工方差/替换证书，或另行明确准入的原始支持证据；不能靠更多同类文件哈希或反复读1来解除。本轮不建立此类新扫描队列。

## 五、对主问题的贡献与边界

上一轮Z/300是退化目标参考下的数值机制，不是已证实的实际抖动原因。当前没有从统计文件中取得该机制的实际支持证书，故仍不改RK4/50、t=0、终点trace、sigma_min、投影、blend或默认推理；旧步数对照与所有负结果不被推翻。

本轮减少的是“是否能凭既有小统计迅速认证真实退化方向”的不确定性：现有身份与保存语义不够。既没有证明实际不存在退化，也没有证明所有误差源都不可识别。

[新标准库分析](../../assets/analyze_c010_support_statistics_provenance_v1.py)一次原生退出0，耗时.0419662秒。三组标量碰撞、六个保存字段、冻结消费者和两份合法JSON元数据均已核对；结果及输入/源SHA见[result.json](../../logs/c010_support_statistics_provenance_CPU_20261108_v1/result.json)、[final_state.json](../../logs/c010_support_statistics_provenance_CPU_20261108_v1/final_state.json)。没有NumPy/Torch导入、项目数组、模型、采样、VJP、更新、远端角色、生成或新质量测量。仅本地原生命令退出被观察，未另登记创建身份，不补独立生命周期认证。

原I/AT全部收益退化、五核心/2890成本、自然度NOT_MEASURED、协调NOT_ESTABLISHED、历史neural最终RNG/flags UNKNOWN及所有STOP/claim/raw null保持。

## 唯一下一步：clean表情条件的“均值压缩”到底是否丢失有效信息

结束本次统计支线，转向不依赖原始方差文件的独立可证伪问题：在固定完整C、原独立Gaussian噪声下，**理想条件clean均值作为gesture条件，何时保留带噪E状态中对G有用的信息，何时确实丢失？当前学得X_E−t*v_E又是否自动具有该性质？**

此前二维Gaussian例只证明该参考的内部时刻系数可逆，不能把它推广到一般条件分布或真实网络。本步应核验最多两项原始条件均值/后验协方差导数依据，再作一般推导，区分支持的仿射包、内点时间、条件均值的充分性/可逆性与学得clean映射的性质；必要时给出一个明确反例。不能把“均值”三个字自动等同有损或无损，也不能将joint Bayes A_E与只有E输入的边缘后验混淆。

相关关键词的本项目记录检索未定位到专门的Tweedie/条件均值充分性分析；这不是全球创新声明。细则见[next_denoiser_information_question.json](../../logs/c010_support_statistics_provenance_CPU_20261108_v1/next_denoiser_information_question.json)。只核验原始文献、既有冻结source与解析标量，不发模型/JVP、数据数组、训练框架或新预算；不重复旧Gaussian网格，不重开x0/velocity条件消融、双向边或detach消融。
