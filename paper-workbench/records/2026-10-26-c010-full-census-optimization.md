# C-010：单次全量扫描优化完成CPU验收，未调用GPU或追加训练

接续[真实GPU计频对照](2026-10-26-c010-GPU-resource-cadence-result.md)，本轮处理剩余的单次全量扫描成本，不调整模型、采样频率或资源预算。**新父模型场、AD、优化器、参数更新和标签读取均0，没有模型/GPU进程或512步重试。**Windows junction故障夹具使用普通cmd辅助进程，与模型执行分开记录。

## 定位与实现

同一4654文件夹的旧扫描器一次cProfile测得约0.755秒、857268次Python调用：4656次checked_stat、4657次resolve、9312次lstat；其中每个节点的is_symlink又重复读取一次状态，逐文件路径解析也占较多时间。没有重跑旧GPU或质量研究。

[最终扫描器v2](../../utils/c010_pinned_output_scan_v2.py)保持全量遍历，不使用增量账本或缓存叶节点大小/属性。目录用LIST_DIRECTORY|READ_ATTRIBUTES句柄固定，保持READ/WRITE共享而不共享DELETE；在目录句柄上检查非重解析点、规范路径和范围，并在遍历结束再次检查。每个叶节点只做一次新的不跟随链接stat，消除重复is_symlink查询和逐文件resolve。实际文件系统操作保留原始规范路径大小写；只有路径比较时归一化。

目录句柄采用Microsoft文档中的[目录打开方式](https://learn.microsoft.com/en-us/windows/win32/fileio/obtaining-a-handle-to-a-directory)，共享/重解析标志依据[CreateFileW规则](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew)。本机真实测试验证：被固定目录及其祖先不能在此期间重命名，关闭后可重命名，叶文件的原子JSON发布仍可进行。

保持原精确规则：消失的*.json.partial_16位小写十六进制文件，只有找到相应普通JSON发布文件才可代计；普通缺失、错误后缀、缺失/目录/重解析点代替项和访问错误均停止；日志仍只计精确.txt/.jsonl后缀，硬链接按名字分别计数。节点类型在枚举后变化会更严格地拒绝；深度超过64层会拒绝，当前训练输出布局仅根和scheme一层。与旧实现一样是保守实时盘点，不是原子目录快照；扫描期间新加入的名字可到下一次盘点才看到。

新的FastLiveResourceGuard保留原owner身份、期限、STOP、Job成员/RSS、输出和日志上限检查，只替换盘点函数。FastCompletedSampleGuard复用已验证的0.25秒完成后计频，CPU检查验证其MRO实际调用新扫描器，没有全局替换原函数。

## 验证过程中发现并保留的问题

首次属性句柄版本未能阻止目录重命名，CPU验收失败，未集成运行器。[失败记录与源码快照](../../logs/c010_pinned_scan_CPU_20261026/attempt01/failure_v1.json)保留；独立本机小测试确认0x80属性权限不足，0x81目录读取+属性权限能得到Win32 sharing violation，修正后再验。

随后v1在26项CPU检查中通过，但追加特殊Unicode目录İfolder测试发现整体lowercase导致路径失效；[真实回归](../../logs/c010_pinned_scan_CPU_20261026/unicode_probe/result_v1.json)保留。没有修改已绑定的v1/v5适配器，另建大小写保留的v2扫描器。旧v5保持关闭，并增加[不可启用的后继提示](../../logs/c010_W32_pinned_resource_adapter_v5_20261026/superseded_unicode_advisory_v1.json)。旧v5从未用于GPU或训练。

## 最终CPU证据与耗时

[最终v2验证](../../logs/c010_pinned_scan_CPU_v2_20261026/attempt01/CPU_verification_v1.json)28项通过，9.812秒。覆盖普通/嵌套/中文/大小写扩展Unicode路径、空目录、日志后缀、硬链接、枚举后增长、精确发布竞态与错误代替项、访问错误、真实root/nested junction、祖先别名下合法root、目录及祖先重命名排除、节点类型变化、成功/异常路径句柄释放、真实PID/RSS及三类资源上限和未缓存STOP。

真实文件符号链接创建因Win32错误1314未获系统权限，单独标记skip，未算通过；没有提权或修改ACL。访问拒绝用注入的元数据错误覆盖传播，不等于真实ACL故障已全面验收。junction真实创建/拒绝/移除均限于本次新测试目录，目标哨兵文件保持。最终验证使用3个普通junction helper；前两次验证的辅助进程不算模型调用。

同一目录各4次旧/新计时，交错AB/BA，**每次总字节/日志字节均精确相等**：

| 目录 | 旧扫描中位耗时 | 新扫描中位耗时 | 比值 |
|---|---:|---:|---:|
| 772文件夹具 | 0.09134秒 | 0.02253秒 | 4.05倍 |
| 4654文件夹具 | 1.15058秒 | 0.24843秒 | 4.63倍 |
| 原83步实际停止目录 | 0.20720秒 | 0.05860秒 | 3.54倍 |

原停止目录只读元数据，没有读取权重/梯度内容或修改产物。这些比值只描述当前CPU/文件系统盘点，不是GPU训练加速比，也没有证明512步能在30分钟完成。

## 独立适配入口和当前边界

[v6资源适配器](../../utils/c010_W32_pinned_resource_adapter_v6.py)及[入口](../../assets/run_c010_W32_pinned_resource_adapter_v6.py)将最终v2扫描器接到owner和worker，保留v3科学/持久记录、原numerical ports、完整CPU读回和原阶段收尾。原训练9GiB启动、6GiB分配/8GiB保留、主机/RSS/输出/日志/时间上限、4224场/512更新/513快照、学习率和目标均未变。

[5项最终适配检查](../../logs/c010_pinned_adapter_CPU_v6_20261026/CPU_adapter_check_v6.json)通过：新协议精确装载、原v3科学谱系loader兼容、科学/预算未变、关闭入口在模型/子进程前拒绝。未重跑旧完整数值/进程/GPU套件。最终证据计28项扫描+5项适配，不把中间26项或旧5项再累计。

[默认v6协议](../../logs/c010_W32_pinned_resource_adapter_v6_20261026/disabled_protocol_v6.json)全部执行/训练标志false，无scope或队列，execution_adapter_schema和entrypoint明确是v6。[交接](../../logs/c010_W32_pinned_resource_adapter_v6_20261026/implementation_handoff_v2.json)绑定最终代码、CPU证据、旧GPU结论和仍关闭的质量模板。

本记录完成时下一项为最小、零更新的大目录GPU验收。后续已完成[真实16场验收](2026-10-26-c010-pinned-scanner-GPU-acceptance.md)：144数组精确一致，测量8场2.056秒，0更新，资源全闭；不能据此宣称512步训练吞吐或质量通过。不再重复本轮文件系统或旧完整GPU对照，不自动启动512步训练或W544质量，原83/512停止及质量STOP保持。
