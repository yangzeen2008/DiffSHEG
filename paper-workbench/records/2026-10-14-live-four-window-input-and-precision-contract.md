# 原四窗实时目标的输入与精度合同

R-2026-10-14-008 / E-276 / D-226，2026-10-14。作者CPU自检，非独立审查。正式论文正文与生产采样器/模型/损失源码保持；无GPU初始化、模型调用、参数VJP或优化器更新，质量未评估，原准入0/2、训练NO_GO。

本轮完成E275提出的CPU合同审查，退出归档固定方向排查。成功修订版5.266秒；使用真实银行、真实生产前缀函数、采样器原始AST前段与完整目标函数，未用模拟网络回调证明网络等价。**尚未生成新的四窗轨迹，尚未执行float64真实CFM或全参数GPU复核**。

## 真实数据和支持范围

原Scott/Lawrence两个已开放train来源、全部74帧GT与5个34帧窗口对应一致，speaker为外部2/4、银行零基1/3。10行实际sem摘要与原来源逐一一致，340值全非零，范围0.1–0.9；未以全零或伪语义代替。GT/sem的16次跨窗重叠逐位一致，全部统计量与原文件及原float32标准差下限一致。raw GT归一化与银行最大差分别2.35e-7（AA）、4.29e-7（face），不称raw文件重新解析或逐位重建。

原mel/HuBERT相邻重叠值不同；已与E149原输入的前5窗口逐位对齐。E149原冻结协议明确使用原生逐窗音频特征，而非连续全局HuBERT流。因此保留原条件，不能把音频重叠不一致直接定为本轮数据损坏或动作抖动根因；本轮没有重提取音频。

原目标硬性要求cold_start提交60帧、self_history提交40帧加20独立历史；全支持按导数阶数分别60/59/58/57及40/40/40/40，seam/interior互斥且并集为full。CPU通过原目标函数的8损失及支持检查：冷例用原归档真实输出；自身历史用真实银行加原归档首帧的**合同fixture**核历史所有权，不能当新生成的self-history结果。真实face_velocity跨入口历史有51个非零梯度，目标历史梯度None；单位内部20帧历史不得detach。

## 明确的诊断精度边界

源码审查发现两项需要同时处理：`randn_like(gt)`会随double历史改用double随机draw；采样器又在float32初始img上调用`normalize_prefix_condition`，使double历史先舍入float32再进入模型。冷单窗结论不能自动覆盖这些后续窗口。

新增[诊断适配器](../../assets/diagnostic_original_noise64_v1.py)使用安装的真实TorchFunctionMode和真实工厂：初始图像保持原float32抽样顺序与值，抽样后无损提升double；已知区噪声显式float32抽样；前缀规范化由double图像决定dtype，保持原double历史及完整梯度。未修改采样公式、时间网格、模型或训练默认精度。

实际执行生产sampler精确AST前段，停止于速度函数定义前，没有网络替代。5个原seed的全部两组CPU随机值与后续RNG逐位一致；真实make_prefix/normalize函数保持历史原值，源10:30共3840坐标梯度全1、其他坐标0。另补核真实工厂和生产normalize函数的原float32空前缀，冷启动draw/RNG/全false mask保持。CPU结果不证明CUDA随机工厂对应性，下一GPU必须显式检查。

原0.01下限float32与float64表示差2.235174181e-10保留。真实CFM入口第188–190行强制音频/动作/身份float32；下一诊断保留真实标签、原随机draw/time及全部损失定义，仅在实际速度入口无损提升double。`cfm_main`维持1000倍主预测项，`original_total`保留全部启用项及(1+sem)重建权重。已核原配置，**实际double CFM/BN未运行**；需复用E265真实public functional_call重放buffer隔离，核主BN仅更新一次并恢复原状态。

## 下一GPU工作具体范围与成本

下一项应实现两个独立所属worker：原cold active0..3/score0..60；原self warm0图外、active1..4/score30..70/history10..30，每物理窗原seed+索引。新轨迹上实时计算8个完整损失，普通/checkpoint比较与联合/分项全参数VJP使用原0.125同序和atol1e-6/rtol1e-4；另核实际CFM及状态。不得填充/重复30帧或代用归档cotangent。

单窗E275实测291.719秒/2200场调用；四窗冷例8800调用，自身历史9200（两条前向各加200次图外warm）。纯线性投影约19.4分钟/20.3分钟，两例39.8分钟，另加真实CFM/完整目标及状态检查；这不是实测四窗耗时、训练吞吐或已签发预算。两份CPUdouble梯度图2,496,675,584字节；四窗图额外CUDA/RSS预算须审核，组件梯度流式回CPU，不能盲复用单窗6GiB上限。

当前仅合同准备通过，完整GPU执行器与预算仍待落地；未自动扩大运行。下一轮先完成适配器CUDA实测和真实double CFM短预检，再发布有QPC固定截止/STOP/所属Job/RSS/CUDA/32MiB输出与物理关闭回执的完整预算。

首版CPU统计断言漏算原floor，r2误要求音频重叠逐位一致，均在任何前缀/目标/GPU执行前退出。原失败、冻结源码/协议保留；r3按真实原数据合同修正审查，未改银行。

证据：[CPU成功结果](../../logs/e276_live_four_window_contract_20261014_r3/actual_outcome_v1.json)、[冻结合同](../../logs/e276_live_four_window_contract_20261014_r3/protocol_v1.json)、[作者复核](../../logs/e276_live_four_window_contract_20261014_r3/author_review_v1.json)、[冷启动及原音频协议补充核验](../../logs/e276_live_four_window_contract_20261014_r3/qualified_author_review_v2.json)、[下一GPU实现设计](../../logs/e276_live_four_window_contract_20261014_r3/next_live_gpu_design_v1.json)、[首版失败](../../logs/e276_live_four_window_contract_20261014/failure_v1.json)、[r2失败](../../logs/e276_live_four_window_contract_20261014_r2/failure_v1.json)。
