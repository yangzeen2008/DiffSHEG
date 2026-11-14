# COMSPEC修复实测与编码器装载期限阻断

日期：2026-10-12；实验：E-211；决策：D-164；记录：R-2026-10-12-053。

本轮修复上次封闭环境缺失COMSPEC的问题，完成3项新CPU检查，并消费一次原240秒、4GiB观测树RSS、零forward预算的真实初始化。[实际结果](../../logs/e211_comspec_model_init_20261012/actual_outcome_v1.json)仍为FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT，outer耗时241.0729542秒，parent耗时240.1186594秒。Torch导入已返回，checkpoint读取已返回；最后阶段是编码器状态装载BEFORE，原240秒期限触发，没有装载AFTER或worker_done。模型加载成功正例仍未取得。

## 封闭环境与CPU证据

[协议](../../logs/e211_comspec_model_init_20261012/protocol_v1.json)冻结COMSPEC为`C:\Windows\System32\cmd.exe`。driver给outer parent、parent给worker两处都显式传递；bootstrap在创建原生Job前检查实际进程os.environ与协议一致。roles v2、pump v2及singleton barrier v1原字节保持，原System32 image、绝对命令行前缀、Job/parent/birth和完整调用账规则保持。

[3项新CPU检查](../../tests/regression/development_sampling_comspec_chain_v1_checks.py)一次PASS，failures/errors/skipped均0；[控制回执](../../logs/e211_comspec_model_init_20261012/control_receipt_v1.json)有效证据36=新3+保存33，没有重跑旧检查，历史suite FAIL保留。CPU检查绑定当前Python3.9的subprocess.py原84724字节及SHA/五字段身份，用标准库AST表达式复核缺失COMSPEC生成短前缀、显式环境生成绝对前缀；另用E210原seq156做纯元数据复放与负例，并检查完整新actor接线。仅把COMSPEC放进Popen child-env而不设置调用进程os.environ不改变该标准库表达式的生成结果。此额外标准库源码是本次CPU诊断材料，不代表扩展原8文件框架/ABI认证范围。

## 真实版本查询子链通过原规则

[parent原始回执](../../logs/e211_comspec_model_init_20261012/parent_receipt_v1.json)保存310个debug事件（正常280、清理30）。ROOT/CMD/CONHOST三个CREATE分别seq1/146/150；每个都有同held-query的13次完整调用、原生birth、parent、同原Job和命令行UTF16原字节，且CREATE均Continue一次。CMD实际image为System32 cmd.exe，Nt60原命令行为`C:\Windows\System32\cmd.exe /c "ver"`，原roles v2准入并继续；CONHOST沿当前CMD出生链准入，实际image为System32 conhost.exe，命令行保留NT前缀原字节。CMD/CONHOST正常EXIT seq197/203、exit0及query关闭已保存。

此次Torch导入BEFORE→AFTER为4.6294039秒。说明本次COMSPEC接线已让真实版本查询子链通过原严格规则，不能倒推旧E210成功或断言某个Torch内部callsite。role_receipt为停止前保存的PENDING，complete=false/first_failure=null；ROOT最终EXIT seq310/code2来自清理原事件，不能把局部子链通过写为整个初始化、角色账本终态或科学实验完成。

## 本次阶段计时与新阻断

[提取账](../../logs/e211_comspec_model_init_20261012/saved_runtime_diagnostic_summary_v1.json)绑定原始actual、parent及26条原owner QPC阶段观察。

| 阶段 | 原owner秒数/区间秒数 |
|---|---:|
| material_capture区间 | 41.5192204 |
| material_recheck_before_init区间 | 41.5186040 |
| bank_decode区间 | 7.7420786 |
| model_material_read区间 | 21.1409897 |
| Torch导入区间 | 4.6294039 |
| inference_source_import区间 | 3.9279408 |
| encoder_construct区间 | 0.5599582 |
| checkpoint_load区间 | 0.2363032 |
| encoder_state_load开始 | 131.4032966 |

三个完整材料核验区间合计104.1788141秒，不含bank_decode。encoder_state_load开始时剩余108.5967034秒；[monitor的phase映射](../../assets/development_sampling_actual_model_monitor_v8.py#L25)在checkpoint_encoder_hash时只发此BEFORE，在model_cuda_transfer时才发AFTER，中间model_load_state_dict另有model_state_load配对。因此此阶段名称覆盖内容哈希、状态装载和GPU迁移，不能把开始到停止的区间当作一次完成的hash/load_state_dict耗时。本次没有model_state_load BEFORE，未保存进入load_state_dict的阶段观测；可能hash没有返回，也可能在它的后置门或下一action前置门被截止，内部实际位置未知。backend_initialized也没有AFTER，worker_done缺失。当前61文件闭包与E210的128文件不同，本次单次阶段观测不能作为统计速度收益、GPU采样加速比或质量结论。

[下一阻断的纯源码诊断](../../logs/e211_comspec_model_init_20261012/encoder_state_source_diagnostic_v1.json)仅沿冻结源定位encoder state装载与资源回调链，未运行Torch、模型或第二次原生尝试。[继承的初始化](../../assets/probe_development_sampling_source_cost_v7.py#L651)先完整nested_tensor_hash，再校验期望encoder hash，再严格load_state_dict。源码成功路径中，V个递归node、T个tensor会产生2V+12T次hash检查回调；每次monitor.guard.check经_InitGuard和原Guard两次entry.sample，触发3次完整native检查，每次都会复核61源码、8运行时的当前身份，以及原parent/worker/Job/RSS/QPC/export。重复的是完整资源/元数据门，此处identity_plan明确raw_sha256_verified=false，不是重复读取checkpoint/source字节并做file_binding哈希。当前没有实际node/tensor计数或逐回调耗时，不能把这条源码重复链直接认定为唯一慢因。

下一项用有界CPU假Tensor保同内容字节/遍历/异常位置，审计逐回调3门能否收束为1次完整门，外层action检查保留；同时给checkpoint内容哈希、strict状态复制和GPU迁移分别补阶段观测。先证明语义和资源否决保持，再另冻结新协议在原预算内取得初始化正例，不直接扩大期限或自动重跑本轮。源码分析不能代替当前缺失的阶段内部实际耗时。

## 原期限停止与物理资源关闭

首因是parent_model_init_execution的原240秒预算ReferenceError，随后parent_final_clock仍记录初始化期限包含cleanup观察；整体FAIL保留。debug原Job停止调用一次返回true，ROOT清理EXIT2；原held process实际Wait返回为7次258后0，随后终核0，timeout为0/七次10ms/0，九次LastError都保存为0、无异常、没有续期，before/after绑定原QPC stop+2秒和原monotonic清理期限。LastError仅是返回时观察值。debug_drain为ORIGINAL_DEBUG_CLEANUP_DRAINED，held最终signaled=true。

内外两个Job均empty=true且checked CloseHandle/closed=true；worker及outer parent Popen都有原八段物理关闭账，primary_failure=null、secondary_failures=[]，cleanup failure_facts为空。内层峰值观测树RSS 1437810688字节，外层1466077184字节。资源关闭回执没有证明模型对象finally、CUDA缓存回收或worker终态；这些仍未知，不用新回执补写旧E208缺失等待值。

## 证据保护与论文关系

冻结current executable静态导入闭包61文件/1379894字节，128原源码上限和16MiB源码输入上限不变；E210全部128源码作为历史raw保护，不删除或放宽旧证据。[保护基线](../../logs/e211_comspec_model_init_20261012/preservation_baseline_v1.json)318件/17073871字节包含旧FAIL、E210 artifacts+final和不可变R052；raw SHA与五字段身份复核保持。R049至R052原件保留，七索引以E211新记录接续。正式正文88504字节及原SHA保持，未读取sealed输出。

本轮解决真实初始化前的shell准入问题，并进一步定位编码器装载阶段预算阻断；这为论文的真实50步reference、25/50同条件零更新成本比较及全梯度复核提供执行前提，还没有产生这些科学结果。actual_model_initialized/实际forward_calls/CUDA终态仍unknown，optimizer_updates=0、quality=NOT_EVALUATED、formal_margin=NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training_admission=NO_GO。工作台严格检查仍有原27开放任务和缺失致谢，不写为论文整体PASS。
