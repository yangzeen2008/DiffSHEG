# C-010：新端点固定风险适配器已实现及静态接线，尚未运行

本轮只完成[禁用协议之后](2026-11-02-c010-auxiliary-bundle-disabled-runtime-protocol.md)约定的新E9/A/B固定风险适配器和静态审阅。没有运行适配器或旧风险launcher，没有读取旧E14、风险行、模型/动作/标签等研究载荷，没有模型构造、前向、反向/VJP、更新、采样或评分。旧研究和接口套件未重跑。

## 已实现的连接

[固定风险适配器](../../assets/c010_auxiliary_bundle_fixed_risk_v1.py)只接收已安装原归档源码的本次后端；公开run首句要求原完整运行开关、当前训练许可及风险定义开关同时开启。本轮三者均未开启，新风险定义execution_enabled=False；没有新增CLI、owner或启动命令。

[RiskQualityBackend](../../assets/c010_auxiliary_bundle_risk_quality_backend_v1.py)继承原关闭的run及已有质量连接器，仅在生成后的_scoring_bundles之前插入固定风险，再把风险索引绑定到最终质量阶段结果。进入风险前要求原训练3010根调用、生成24000根调用及总27010均完整；全部30份生成回执和本次capture文件绑定先成立，然后才打开dev GT/sem。原训练、采样与物理评分方法没有改写，不能跳过风险阶段只返回质量结果。

E9来自本方案固定父点；A_nine/B_four必须是**本次输出根目录**的arm/model/e014.tar，端点清单必须声明epoch14、755额外更新、对应模型状态摘要；加载时核对epoch/total_it和文件/模型摘要。旧E14路径和模型列表不被调用。风险模型逐个构造原encoder并冻结、eval，不构造trainer或优化器。

## 原损失与固定条件如何复用

运行体只会从原脚本提取loss_class和fixed_fm_function两个函数定义，不执行它的模块常量、prepare、worker、run或读取旧模型的model_hash。原函数内OUT路径通过严格两个源码别名映射到本次bound_sources下的trainer与FM文件；两个归档源码的SHA仍对原协议核对。

静态loss闭包精确包含backward_G及八个纯helper，不包含constructor、forward生命周期、update、step、train、load/save等方法；方法中没有Tensor.backward或optimizer.step。原FM training_losses函数体保持，仍只由局部namespace提供固定noise/tau，不替换神经网络的torch namespace。原条件features、normalize_prefix_condition、噪声种子表达式及loss对象赋值的AST与历史源码一致。这里的backward_G是损失计算函数名，不能记为实际反向。

固定原epoch9损失权重，保留全部九项already-weighted FP32标量；按原顺序重建并核对九项总值，另按既定四项顺序做FP32加和。原训练用的live-graph/requires_grad检查不装入无梯度风险阶段，不为了过检查伪造requires_grad或新建反向图。所有分项及两个总值一起保存，不直接比较A九项总值与B四项总值来判胜。

每批只做一次模型前向，输出复制到CPU后分别计算整批与逐窗loss；包括两个总值在内，沿用原绝对1e-4＋相对2e-5×|批量值|的batch/sample分辨限，不新增神经网络查询。逐批核对固定draw次数与全局RNG不被eval模型消耗；每端点前后模型参数/缓冲摘要不变、无梯度，整阶段结束恢复原RNG。上述运行断言本轮尚未实际执行。

## 网格、汇总和完整保留

网格保持16 train/100 dev窗口、8个tau中点、2个noise seed、no_prefix/GT20_std002及0.2/0.8混合，batch≤16。每端点256次根调用、三端点最多768次，共11136行。阶段建议600秒，计入原单次总截止；全运行总根调用到27778，超量或不完整不能写成PASS。

每行保存九个分项和original_nine_total/selected_four_total，共11个标量。汇总按源内等窗/等tau/等seed，再0.2/0.8前缀混合、源间等权；保留各来源/各前缀层。三端点×两个split×11个标量共66个全局汇总量。A/E9按相同九项总值核对操作效果，B/E9按相同四项总值核对操作效果，B/A仍保留每个相同定义字段的差异，不把不同目标总数值互相作比较。逐源方向沿用原absolute1e-5＋relative1e-4×|baseline|分辨率；不作总体收敛、独立样本显著性或唯一根因结论。

全部行按每片最多256行、单JSON≤1 MiB、风险子树≤32 MiB保存。完成前必须从实际落盘index及带SHA分片逐值重建11136行，核对无遗漏/重复、每个条件三端点严格配对，再写汇总及完成收据。失败保留已落盘分片、未落盘行计数和已消费调用量，未完成不会升级为完整风险；文件写失败不自动重试同一片。异常/RNG/清理与存储实现仍未动态验收，不把这些源码分支当作故障恢复认证。

## 本轮静态证据与剩余缺口

[禁用风险定义](../../logs/c010_auxiliary_bundle_fixed_risk_CPU_20261102/disabled_fixed_risk_definition_v1.json)、[禁用新接线规格](../../logs/c010_auxiliary_bundle_fixed_risk_CPU_20261102/disabled_risk_quality_wiring_spec_v1.json)和[静态回读](../../logs/c010_auxiliary_bundle_fixed_risk_CPU_20261102/static_readback_v1.json)已生成。三份新源码编译通过，原纯闭包、条件/噪声/损失对象AST保持检查通过；只执行prepare，未导入Torch/NumPy/模型。NPZ/父点绑定只是沿用已冻结声明，本轮没有重新读这些载荷或认证其当前字节。

实际adapter调用、模型/前向、反向/VJP、优化器更新、新评分、研究载荷读取、新合成测试及旧套件重跑均0。原后端、风险脚本、原禁用协议、v4恢复和28项合成验收证据哈希保持。没有正式运行目录、令牌、子进程或后台队列。[最终交接](../../logs/c010_auxiliary_bundle_fixed_risk_CPU_20261102/final_handoff_v1.json)。

FIXED_RISK从“缺失代码”变为“实现和静态接线完成、运行未验收”，不是已得到新风险读数。外部完整owner、训练产物IO/缓存路由及阶段/调用/文件/磁盘配额仍是启动前实现缺口；真实消费者链、梯度连接、checkpoint重放与真实质量仍未认证。所有训练/执行标志仍false，owner_budget/output仍null，本轮不解除禁用或申请训练许可。

## 下一唯一非训练项

只实现并静态审阅**本次新产物的训练IO与文件配额策略**：保留旧零更新只读策略不变，严格区分只读父点/训练缓存/既有结果与本次新输出，明确checkpoint原子暂存、RNG旁件、capture/评分输入及JSON分片的允许路径和总量/日志/磁盘限额。保持默认拒绝和禁用入口，不写真实checkpoint/动作、不读研究载荷、不启动训练/前向/VJP/更新/采样/评分，不增加旧接口或研究复查。完整owner及运行验收缺口继续保留。
