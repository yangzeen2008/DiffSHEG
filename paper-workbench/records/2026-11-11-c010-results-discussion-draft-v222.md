# C-010 结果与讨论 v222：协议资格被源片段格式中断，运行性质仍未知

2026-11-11。接续[v221](2026-11-11-c010-results-discussion-draft-v221.md)的终态协议资格单元。**原执行技术STOP/native双exit1，无result.json；8个运行协议用例实际执行0，协议H为UNKNOWN_ZERO_RUNTIME_FIXTURES_EXECUTED。** 不修改或重跑这个版本，不以私有接口已写好或AST检查到达作为运行资格成功。

已有直接信息：实际v221全局error碰撞被拒绝，8个AST负例及1个函数局部正例已到达；后续对旧toy片段调用`ast.parse`时，把带一个顶层缩进的片段当完整Module，产生`IndentationError: unexpected indent (<unknown>, line 1)`，从而没有进入运行用例。这是源码/解析接口缺陷，未否定或证明类型化终态设计。

## 本轮实现与实际到达的范围

新增私有[协议API](../../logs/c010_terminal_protocol_JSON_CPU_20261111_v1/private_protocol.py)与[集成示例](../../logs/c010_terminal_protocol_JSON_CPU_20261111_v1/private_example.py)：frozen Failure/TerminalEnvelope记录、结果及资格回执不可变字节、无失败/恢复PASS/结果存在/资格绑定的发布门、独立消费锁防止重用旧不可变状态重复发布；资格函数在独立globals重建，拒绝闭包/可变默认值，显式bytes输入，不传终态/发布器。代码可调用，但其8个运行性质尚未资格通过，更没有完整科学worker接入或模型训练准入。

实际读取的是v221绑定源/STOP/恢复/端点负例与新私有API，共9输入；不执行旧worker。源审计对原7个error写点只允许6个精确主流程位置，拒绝真正第185行toy写入；8个植入AST例包括模块for/嵌套绑定、global、nonlocal、反射、named-expression、for变量和异常变量，函数局部error为正控制。原completion计数为actual_collision_rejections1/AST_negative8/AST_positive1。原`AST_scope_qualification.json`写入安排在后续片段检查之后，故该文件也未产生，不能补写为原运行回执。

## 直接失败机制与源级适配证据

实际失败调用是`scan(oldtoy,{'error'})`，scanner入口直接`ast.parse(source)`。旧toy是嵌入在v221主模块try体中的缩进文本，并非独立模块。前面的实际worker和合成模块字符串可解析，后者的源形式未在审阅中覆盖；4份审查PASS不应解释为这项接口已经正确。

独立协调侧只作文件/AST元数据核验：原raw片段当Module确实报同类、同消息、同第1行错误；以显式`indented_fragment`模式去共同缩进后，所得AST与原worker第179–188行直接嵌入的语句序列完全相等，并且error碰撞仍是模块控制流内写入、映射到原第185行。没有把它包成函数从而把全局污染伪装为局部，也没有运行私有协议回调或模型。

[显式源形式适配器](../../logs/c010_terminal_protocol_STOP_complete_JSON_20261111_v1/fragment_source_adapter.py)提供module与indented_fragment两种明确模式；[源接口审计](../../logs/c010_terminal_protocol_STOP_complete_JSON_20261111_v1/source_fragment_interface_audit.json)绑定raw/normalized SHA、原嵌入跨度与AST相等证据。该等价仅针对这个已绑定片段，不是任意textwrap.dedent语义证明或8运行用例通过。

原error还保留`TRACEBACK_FORMAT_FAILED_ORIGINAL_ERROR_RETAINED`。二次格式化失败的完整异常/调用栈没有捕获，原因保持UNKNOWN_NOT_CAPTURED；不从源猜测成已证实的文件权限或其它故障。直接解析接口缺陷已有充分证据，不重试原worker来补未知。

## 退出、代价与未知

新30whole24worker6exitsoft20forecast8，实际whole3.531、worker.984、独立退出1.172秒；准备传输2.250及初始pin/noactive1.828秒分别计时。本机AST协调/工程发布未全计时且非零，未进行研究数值内核或本地运行协议用例。CPU1/RSS256MiB/input2/output2单1MiB、family32GiB/freeRAM16/disk48/prep180均保持，无GPU上下文/数值模块/模型/权重/AD/FK/候选/ODE/训练。输入169,405 B包括源码，沿用原字段input_JSON_bytes并注明其范围；最终8输出2,033 B，peakRSS25,137,152/final25,149,440 B，worker family18,846,445,284/外部18,846,235,086 B不同范围分记。

唯一一次native双exit1、无强停/noalive8SHA，PythonRNG未变；原STOP/claim/错误文本/源SHA保持。[原STOP](../../logs/c010_terminal_protocol_JSON_CPU_20261111_v1/readback/completion.json)、[状态](../../logs/c010_terminal_protocol_JSON_CPU_20261111_v1/readback/state_restoration.json)、[账本](../../logs/c010_terminal_protocol_STOP_complete_JSON_20261111_v1/all_cost_time_and_calls.json)、[收束](../../logs/c010_terminal_protocol_STOP_complete_JSON_20261111_v1/final_state.json)。

6995条旧绑定、I/AT负结果/v5、v221原worker终态H未知与独立已存端点87rawUP/2cosDOWN反证、所有旧完整成本/STOP/claim/SHA/未知计数保持。v222新增8运行性质未知、缺失AST回执/result、二次格式化异常未知均不回填。自然度、协调、原neural最终RNGflags不改变；默认推理/用户改动/旧权重数据不改，无Git提交推送。

## 唯一下一步

`EXPLICIT_SOURCE_FORM_ADAPTER_AND_FIRST8_TYPED_TERMINAL_RUNTIME_QUALIFICATION`：在一个新不可变完整单元中接入显式源形式适配器，先验证3个源形式例（真Module、真实片段与原AST等价、错形式作为预期负例），再首次执行原先尚未执行的8个运行协议例。编译每个实际源/片段时必须采用manifest声明形式，保留真实全局写入语义，不能只测一个“已正确缩进”的替代输入。

同单元完成接口、受影响AST负例、8运行例及退出；源阶段与各运行例立即单独落回执，后续失败也保留已完成证据。终态例外诊断直接保留类型/消息/形式/行号，不依赖可失败的完整traceback格式化。旧v221/v222原worker不改不重跑，无模型或训练预算；新30秒CPU/原资源与停止恢复条件详见[下一单元](../../logs/c010_terminal_protocol_STOP_complete_JSON_20261111_v1/next_single_unit.json)，当前尚未启动。若再失败，记录具体反例关闭版本并转独立有价值分析，不将准备无限拆分。
