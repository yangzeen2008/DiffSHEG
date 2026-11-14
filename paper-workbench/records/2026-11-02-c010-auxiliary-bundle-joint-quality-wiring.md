# C-010：整网联合质量决策层已实现和静态接线，未调用判据或评分

本轮完成[v4零更新验收之后](2026-11-02-c010-zero-acceptance-v4-pass.md)的唯一范围：整网对照自动联合质量判据的CPU源码实现及静态审阅。没有运行模型、训练、采样、物理评分或新旧指标判定；不是新增质量结果。

## 复用的原规则

[新内存判据](../../utils/c010_auxiliary_bundle_quality_v1.py)直接引用原_core和_metric，五核心收益计算、0.95阈值及零基线条件不变。物理代价循环与原_costs的AST完全一致，只去掉旧小头的protected_values_equal检查；不会伪造该值为True。全网络结构保护明确为NOT_APPLICABLE_FULL_NETWORK_PHYSICAL_COMPARISON_ONLY，原小头规则及其历史结果不修改。

每例保留native173、64分段误差、52世界手部误差，共289个原物理代价坐标；72项原自运动能量字段保留用于验证和收益计算。原五核心为左右手臂段内jerk、左右手臂整段幅度失配和合并手臂姿态RMS。RMS先在源内等权汇总种子能量、再对五源等权、最后开方；幅度误差按原算术均值。不是按说话人重新加权，也不将多个成本坐标当独立样本。

固定五源×两seed×三轨共30份指标，分别组织A/E9、B/E9、B/A。每个比较保留10×289=2890条完整代价差异，三组8670条；任何单例单项candidate>baseline均为退化，不加容差、不用均值抵消。即使退化门失败，也保留全部五项收益和全部成本明细。B的增量支持仍要求B先相对E9通过联合门、相对A无任何物理退化、五核心全部不差且至少一项正基线改善5%；不比较A/B不同损失总值来判胜。

## 新连接与证据边界

[独立JSON消费者](../../assets/consume_c010_auxiliary_bundle_quality_v1.py)只接受显式新运行清单和固定30份完整指标/输入绑定。它核对generation屏障、case/source/seed/track、原指标源码、固定五源JSON骨架、实际文件SHA、标签/条件/噪声摘要和GT能量的跨轨/跨seed一致性。不会打开checkpoint、解码动作数组、调用原指标生产器或加载模型，也不自动发现旧指标、封存结果或旧16例作为新面板。

生成capture与评分bundle使用的规范数组摘要定义不同，不能直接拿两个不同算法的摘要比较相等。原后端在装配bundle时检查数组与生成回执，本消费者绑定这些文件字节，但不重算capture→bundle数组相等；producer_authenticated始终false，也不声称独立验证了生产者或真实运行身份。三轨必须全部有数据，不接受仅A/B或缺E9；合成内存输入始终标为SYNTHETIC_DECISION_ONLY，不因数值过门而得到真实通过身份。

为避免既往“大结果JSON超过单文件上限”的问题，所有regressions和all_cost_differences按每片最多256条写出，单文件最多1 MiB、总输入/输出各32 MiB，独立消费者60秒；保存后的完整判定必须从带哈希分片精确还原。空退化列表也有明确长度和摘要，不删除任何收益或退化。中途失败保留已有文件，不自动重试。

[独立禁用连接器](../../assets/c010_auxiliary_bundle_quality_backend_v1.py)继承原RealBackend.run及其首句关闭的训练准入；仅扩展_score_cpu：先保留原30份物理指标，再启动独立CPU JSON子进程读取清单。共用原score阶段截止时间和owner资源检查，不为新子进程续时。模块置于assets，避免提前导入新utils模块污染归档模型的隔离导入名单。旧真实后端、原禁用训练规格、所有零更新入口与v4证据均保持。

数值REGRESSION_STOP或NO_MEANINGFUL_JOINT_GAIN_STOP是完整评价的合法结论，不冒充运行失败；缺失证据则停止。即使数值过门也仅是开发面板筛查，runtime_admission=NOT_EVALUATED、default_promotion=False，无自动训练延长、默认推理提升或总体目标偏移结论。

## 本轮实际检查

[禁用新接线规格](../../logs/c010_auxiliary_bundle_quality_CPU_20261102/disabled_quality_wiring_spec_v1.json)、[静态审阅](../../logs/c010_auxiliary_bundle_quality_CPU_20261102/static_revision_readback_v1.json)及[保留绑定](../../logs/c010_auxiliary_bundle_quality_CPU_20261102/source_preservation_v1.json)已保存。四份新源码编译通过；原五核心公式直接引用、物理循环AST、继承关闭入口和不续score截止时间均已核对。仅执行元数据prepare和字段集合枚举，未导入Torch/NumPy/模型。

实际0模型/前向/反向/VJP/更新/采样/物理评分/研究载荷读取，0判据evaluate调用，0新增合成运行；旧套件、旧恢复验收和CPU完整依赖导入未重跑。训练规格training_authorized/execution_enabled/execution_ready仍false，owner_budget与output仍null，没有创建正式启动命令或运行目录，无后台队列。

**判据、清单消费、分片回读和子进程连接目前只有静态证据，未通过动态验收。** 新代码不代表全流程就绪，也不重新解释旧质量结果。[本轮交接](../../logs/c010_auxiliary_bundle_quality_CPU_20261102/final_handoff_v1.json)。

## 下一唯一非训练项

只对这个新增判据做一次有界、明确标为合成的纯JSON语义验收：覆盖五核心/源内种子和源间权重、任一物理代价退化即STOP、缺失/错配来源拒绝、合成身份不升级，以及完整明细不丢失。只构造假标量和元数据，不读旧分数/真实标签，不调用模型或物理评分器，不重跑旧研究/接口套件。独立真实CPU消费者及整网质量仍未实测；本阶段没有训练、生成或正式评价授权，也不启动它们。
