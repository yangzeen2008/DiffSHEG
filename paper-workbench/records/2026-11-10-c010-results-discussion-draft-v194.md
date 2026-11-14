# C-010 结果与讨论 v194

2026-11-10；承接[v193](2026-11-10-c010-results-discussion-draft-v193.md)。**无模型四格标量核验在Torch导入阶段STOP，0标量/AD，实际四格仍未知。** 独立核验官方v2.7.1源码确认，cast反向把梯度转回原输入dtype；所以FP64诊断叶上的差异还不能直接当作原生FP32模型输出或参数梯度差。中点例的差异可在这个接口再次舍入后消失。源码结合符号推导不是运行成功或动作质量证据。

## 真实运行态优先于raw COMPLETE

本轮沿用固定.158主机身份/账户/指纹。五个Torch运行时文件含torch_cpu.dll有独立SHA；v1冻结未激活，激活前补齐同机已核验platform helper/record及临时目录缓存后另建v2，v1全部保留。缓存helper对实际Windows元数据逐项核对，不替换平台函数，并在finally恢复缓存身份与环境。3源SHA审查/6gate/8scope负fixture通过后v2只激活一次。

运行时5+platform2文件SHA通过，累计252466378bytes。Torch导入记录lazy capability调用栈，`traceback→linecache→tokenize.open`要回读本worker.py；它既不在7个输入路径中，也不在两个运行库目录下。可见调用栈其它文件均在运行库内；这是充分的直接源解释，但audit未记录具体open路径，不伪造逐路径观测。

更严重的是except写成`error=traceback.format_exc()`：格式化再次读相同源码并抛错，赋值未完成，finally仍见error=None/result=None，于是发布**raw completion COMPLETE/error null**，却没有result或scalar_certificate。原生worker与launcher都退出1，stderr有原导入错误和格式化二次错误。控制器要求原生双0才认成功，因此正确收束为**STOP_CLOSED_NO_RETRY**。raw状态原样保留，不能凭它宣称四格成功；也不将库导入的系统元数据工作算新科学观测。

anchors/affine前向/物理scalarAD/affineVJP/模型/权重/数据数组/随机张量/候选/训练持久更新全部0。没有重试或修补该worker；当前是第二个不同阶段的白名单遗漏，不把两次不同对象/新错误证据伪称三次同一无新信息阻塞。旧基点和本标量失败单元均封闭，后续转独立分析。

## 原始来源核验与新的接口限制

已保存官方tag的4份原文全字节SHA，不执行下载源码。直接核验[derivatives.yaml](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/tools/autograd/derivatives.yaml)：`_to_copy`的输入梯度规则传入原input options；[FunctionsManual.cpp](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/torch/csrc/autograd/FunctionsManual.cpp)中`_to_copy_backward`实际将incoming gradient转回这些dtype/device选项，mul反向则乘另一实值输入。独立[CopyBackwards实现](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/torch/csrc/autograd/functions/tensor.cpp)也明确转回source options。函数声明与实现相互一致；保存字节行号载于来源审查。

因此，cast的抽象导数可视作identity传递，但**实现中的梯度dtype转换仍可能舍入**。原生预测已由先前合法源码审查确定为FP32；若要讨论对模型G参数的实际反传，必须把物理adjoint转回这个原接口。common detached FP64 leaf是另一个诊断对象，不能跳过边界。

v193条件中点x=σ=1、μ=2⁻²⁴的四格符号结论保留：common FP64 leaf上对角梯度差2⁻²⁴、交互2⁻²⁴。新增接口推导：原FP32输出接口上，control cotangent=1，intervention cotangent=`R32(1+2⁻²⁴)=1`，差为0。这是基于源码规则和ties-to-even条件的**精确符号反例**；不是这次运行值，也不是实际项目梯度。它说明“FP64叶差显著”不保证模型输出接口差异保留，更不能由norm推loss权重或训练收益。

官方tag与先前安装版本对应，运行时5文件SHA固定；仍没有full build/source/compiler/dispatch等价证明，失败导入也没有测任何实际cotangent、CPU/CUDA舍入或项目G Jacobian。FM抖动/幅度失配及旧有限余项的实际精度贡献继续未知，不归因曲率。当前减少的是cast反向语义及诊断叶→真实模型接口的解释歧义。

## 全部代价与当前未知

新30whole/15worker/15exit，soft12留3；CPU1/RSS2GiB/input1GiB/output总单1MiB，family32GiB/freeRAM16disk48，CPU标量/禁CUDA初始化，原资源上限不增加。whole **4.172秒**，worker **1.578秒**，退出回读 **1.172秒**。运行时源准备 **3.891秒**、激活准备传输 **2.281秒**分列，总6.172秒；准备只传2份platform支持源/metadata，无模型或数据输入。官方源下载4.546秒另计；本机实现/审查/推导/发布未全计时非零，旧3小时不carry。

RSS peak/final 345706496/345706496bytes，worker/external family峰18846266866/18846235398分列。completion前输出1216、全部回读5737bytes；只完成导入前一次runtime哈希，计划导入后重哈希未到达，不能宣称前后SHA都验证。原生双1，无强杀/noalive/8份输出SHA。

Python RNG自worker开始未变；platform/tempfile缓存身份、TMP/TEMP环境恢复，最终资源PASS。**Torch/NumPy postimport snapshot未到达，当前RNG/flags未知**。state的CUDA_initialized=false由torch变量尚未成功绑定时的短路分支生成，不能当实际后端最终态查询成功；CUDA最终态资格UNKNOWN。无模型参数需恢复；这些未知不回填v193成功恢复、v188或原neural历史未知。

5317条继承绑定逐字保留。I/AT/讨论v5、旧全部收益与退化、旧闭域/参数半候选关闭、所有数据/权重/SHA/STOP/claim及未知计数不变。自然度NOT_MEASURED、协调NOT_ESTABLISHED，没有新动作质量收益。无活跃worker、队列或预算余额，不改默认推理/Git/用户变更，不操作其它计算主机。

## 唯一下一步

`SAME_PHYSICAL_COTANGENT_ORIGINAL_FP32_INTERFACE_PULLBACK_CONDITIONAL_ROUNDOFF_LEMMA_OR_CLOSE`：转**不导入Torch的独立条件性pullback误差引理**。固定同一物理cotangent j和表示为FP32的σ，比较回到原FP32接口的`P32=R32(σR32(j))`与`P64→32=R32(R64(σj))`。显式u32/u64/eta32/eta64、无溢出/渐进下溢条件，自推逐坐标及L2界，保留σ缩放绝对项和已知prefix零mask；再分清j相同与实际j32/j64不同的未知项。

只在固定.158用stdlib Float/80Decimal做一个源绑定证书，0Torch/模型/数组/AD/候选，另冻<=30whole15worker15exit和原资源上限/准备分计。完整推导、负fixture和finally一次做完；不以小的条件相对界代替实际项目cotangent/Jacobian实测，不修复或复跑本失败单元。本轮不发下一预算。

证据：[真实退出](../../logs/c010_affine_fourcell_scalar_CPU_20261110_v2/native_result.json)、[原始raw COMPLETE](../../logs/c010_affine_fourcell_scalar_CPU_20261110_v2/readback/completion.json)、[错误栈](../../logs/c010_affine_fourcell_scalar_CPU_20261110_v2/readback/worker.stderr.txt)、[状态真值审查](../../logs/c010_affine_fourcell_scalar_STOP_complete_JSON_20261110_v1/source_import_status_audit.json)、[原始cast接口审查](../../logs/c010_affine_fourcell_scalar_STOP_complete_JSON_20261110_v1/primary_cast_interface_audit.json)、[全部代价](../../logs/c010_affine_fourcell_scalar_STOP_complete_JSON_20261110_v1/all_cost_time_and_calls.json)、[收束入口](../../logs/c010_affine_fourcell_scalar_STOP_complete_JSON_20261110_v1/final_state.json)。
