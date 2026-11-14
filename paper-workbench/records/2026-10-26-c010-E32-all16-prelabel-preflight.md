# C-010：修复E32评分读取顺序，全部16例原始捕获先于任何GT读取

2026-10-26。接续[E32独立评价入口](2026-10-26-c010-E32-independent-quality-implementation.md)的衔接审查，发现具体顺序缺口：v1虽然已核对全部生成文件绑定及进程退出，但单例循环中先调用`development_label`，随后`measure_capture`才调用原`_verify_arrays`复核历史/提交/保护及噪声。晚序原始内容若不合契约，可能已有GT被读取。**本轮新增v2全16例标签前原始预检，旧v1源码、协议和结果不修改。**

这不是观测到真实E32运行失败，也不是新的抖动根因；真实学习、动作生成和评分均未启动。

## 两层先验收、后标签

原有生成正常退出、固定16例完整索引、精确进程身份及文件摘要屏障保留。在此之后，[新预检](../../utils/c010_E32_quality_preflight_v2.py)逐例读入全部34个原始数组，复用原`_verify_arrays`及噪声摘要算法，先核对：

- 原始捕获schema、完成状态、来源、E32头摘要与包装身份；通用捕获仍不冒充训练谱系。
- 800+800场及原stage/commit/history计数，零更新/反传、临时hook移除和graph-free标志。
- 自身20帧前缀、whole-frame掩码、未知区无未来动作、唯一60帧提交及168维保护。
- 原始噪声重算摘要，以及与缓存C32参考相同的条件/噪声身份。

**全部16例通过后，才读取归一化数组或构造开发标签读取器。**随后仍在每例GT读取前复查当前文件绑定和原始内容；原物理producer继续保留自己的验证。一次只持有一例数组，不把16例全部留在内存。预检失败另存前缀完成数及`label_payload_reads=0`，不生成指标或部分质量结论。

未来会多一次有界原始数组读取/验证，但不增加模型场、梯度或更新，也不增加CPU/资源预算；超过原上限仍停止。原捕获不归档stage张量，因此预检没有声称独立重算全部stage比较，仍保留原live计数的证据边界。

## 针对性故障验证

[新增回归](../../assets/verify_c010_E32_prelab_raw_v2.py)使用新造NumPy捕获数组与明确的合成来源，没有读取真实动作、权重、归一化或GT载荷。7项检查通过，约15.453秒：

- 完整16例合成原始结构通过，但只返回预检状态，不产生评分。
- 第16例的历史、噪声、掩码、提交、头摘要、完成状态或条件错配均停止，已验证前缀为15例、GT读取为0。
- 以依赖注入的合成元数据和数组调用实际`score`函数体，注入第16例历史错误后，16份合成数组均已进入预检，**标签读取器构造0、归一化数组加载0**；失败收据明确标记合成来源。
- 缺例、重复例和合成数据冒充真实来源均拒绝；静态顺序确认v2预检先于`BoundInputs`及标签调用。

生成、强度、池化和原质量比较函数与v1是同一Python对象。物理producer、五核心/全部局部门、C32比较、必要纠正强度和资源上限均未改变，未重跑旧接口或质量套件。CPU加载框架仅由原数组验证helper的模块依赖引入，CUDA未初始化，模型forward/AD/参数更新/优化器均0。

## 独立版本与当前状态

[v2契约](../../utils/c010_E32_quality_contract_v2.py)使用独立启动身份；[v2入口](../../assets/run_c010_E32_quality_v2.py)的最终完成收据额外绑定`raw_preflight_v2.json`，必须包含实际同次16例预检及零标签读取证据。不能把旧v1评价scope直接复用到v2。旧学习与质量源码、协议和评分保持原样。

[默认v2模板](../../logs/c010_E32_quality_preflight_v2_CPU_20261026/disabled_template_v2.json)仍endpoint=null、execution/ready关闭，没有启动scope、尝试目录或运行队列。[公开CLI拒绝与同函数核对](../../logs/c010_E32_quality_preflight_v2_CPU_20261026/unchanged_math_and_disabled_CLI_v1.json)通过。本轮只修复评价前的数据验收顺序，没有新增真实质量或FM因果证据；真实E32端点及GPU/评分流程仍未验收，暂不追加训练的范围保持。

证据：[源码衔接差异](../../logs/c010_E32_quality_preflight_new_CPU_20261026/source_derivation_v1.json)、[CPU回归](../../logs/c010_E32_quality_preflight_new_CPU_20261026/attempt01/CPU_result_v2.json)、[最终交接](../../logs/c010_E32_quality_preflight_v2_CPU_20261026/implementation_handoff_v2.json)。
