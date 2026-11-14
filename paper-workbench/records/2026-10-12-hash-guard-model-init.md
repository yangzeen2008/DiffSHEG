# 哈希资源回调收束与一次原预算初始化

日期：2026-10-12；实验：E-212；决策：D-165；记录：R-2026-10-12-054。

E212哈希回调完整native检查3→1及精确分段已接通；CPU新6+保存36=42通过。唯一初始化outer241.229秒，原预算初始化仍FAIL，模型成功正例未取得；checkpoint内容哈希AFTER记录=true、strict装载BEFORE记录=true、CUDA迁移BEFORE记录=true。模型初始化=unknown，实际forward=unknown；原期限11次held Wait和两Job/Popen关闭保存，61当前源/357历史保护。补GPU迁移后置门、loaded-model state_hash及终核的分段观察，并对剩余完整资源检查做有界CPU分项计时；保留原否决后，再冻结新协议取得原预算初始化正例。 [actual原件](../../logs/e212_hash_guard_model_init_20261012/actual_outcome_v1.json)状态为FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT；parent耗时240.1567614秒。自动重试0、预算扩展false、optimizer_updates=0。本轮没有采样、长训练或sealed输出解码。

## 改动和CPU复核

[冻结协议](../../logs/e212_hash_guard_model_init_20261012/protocol_v1.json)保留原240秒初始化、4GiB观测树RSS、零forward、270秒外层watchdog、两条原2秒清理期限。封闭COMSPEC、debug pump v2、roles v2、singleton barrier v1和原严格进程准入均保留。

新[monitor v9](../../assets/development_sampling_actual_model_monitor_v9.py)仅为checkpoint/model两条内容哈希回调提供注册对象绑定、生命周期及首因保持的tensor_hash_check。每个回调直接执行一次完整native check，替代旧_InitGuard/Guard内三个完整native检查。每个tensor操作前后、每个递归node前后检查仍保留；原nested_tensor_hash的遍历、字节约定、detach/cpu/contiguous/numpy/tobytes/SHA更新顺序和异常位置不变。V个node、T个tensor成功路径仍有2V+12T回调；CPU单tensor14次、dict含单tensor18次。真实模型tensor/node计数及逐回调耗时没有测得。

每次完整native check保留新鲜QPC域/单调/原期限、STOP、当前源码及运行时身份、原owner/worker出生/映像/argv、同Job/singleton/query句柄、观测RSS和导出上限。identity_plan明确raw_sha256_verified=false；这里复核资源和文件身份，不是每次重新读取checkpoint/source原始字节。外层action、state_hash前后门和严格load_state_dict(strict=True)、readonly/eval/CUDA顺序保留。

3→1减少了独立观测次数；不宣称删除的观测与保留的观测瞬时等价或连续执行保证。旧inner Guard CHECK行/owned_clock_receipt由native trace及原首因账承接，冻结tensor_hash_receipt保留；外层资源遥测保持。[6项新CPU检查](../../tests/regression/development_sampling_tensor_hash_guard_v1_checks.py)一次PASS，错误/失败/跳过0，[控制回执](../../logs/e212_hash_guard_model_init_20261012/control_receipt_v1.json)有效证据42=新6+保存36，旧36未重跑、历史suite FAIL保留。假Tensor/假native否决不能替代真实运行或证明瞬时观测等价。[独立源码复核](../../logs/e212_hash_guard_model_init_20261012/source_peer_review_v1.json)一次PASS，无阻塞。

## 本次分段和停止位置

checkpoint_encoder_hash、model_state_load、model_cuda_transfer分别成对发BEFORE/AFTER；原22名称/44事件/2048字节单行上限不变。AFTER证明操作返回，写入在外层后置门之前，不能单独证明整次初始化成功。

[提取账](../../logs/e212_hash_guard_model_init_20261012/saved_runtime_diagnostic_summary_v1.json)绑定actual、parent及原owner QPC观察。最后阶段为model_cuda_transfer AFTER。完整三段材料核验区间合计103.9437546秒（不含bank_decode）；内容哈希BEFORE的owner秒数130.1691835，AFTER已保存=true；strict状态装载BEFORE/AFTER已保存=true/true；CUDA迁移BEFORE/AFTER已保存=true/true。内容哈希、strict状态装载及GPU迁移均已保存AFTER；后续迁移后置门、loaded-model state_hash和终核尚无独立阶段观察，精确失败位置未知，不能据此断言已进入或完成模型哈希。

| 阶段 | 边界 | 原owner秒数 | BEFORE→AFTER区间秒数 |
|---|---|---:|---:|
| worker_ready | BEFORE | 1.7865592 | 未配对 |
| worker_ready | AFTER | 1.8009411 | 0.0143819 |
| material_capture | BEFORE | 1.8199211 | 未配对 |
| material_capture | AFTER | 43.4299621 | 41.6100410 |
| material_recheck_before_init | BEFORE | 43.5336969 | 未配对 |
| material_recheck_before_init | AFTER | 85.0471330 | 41.5134361 |
| framework_enable | BEFORE | 85.1317984 | 未配对 |
| framework_enable | AFTER | 85.1558511 | 0.0240527 |
| bank_decode | BEFORE | 85.1872151 | 未配对 |
| bank_decode | AFTER | 92.8227628 | 7.6355477 |
| model_material_read | BEFORE | 92.8969965 | 未配对 |
| model_material_read | AFTER | 113.7172740 | 20.8202775 |
| backend_initialized | BEFORE | 113.7192527 | 未配对 |
| nvml_target | BEFORE | 115.4041713 | 未配对 |
| nvml_target | AFTER | 116.7851368 | 1.3809655 |
| torch_import | BEFORE | 117.0083111 | 未配对 |
| torch_import | AFTER | 121.2371245 | 4.2288134 |
| target_verify | BEFORE | 123.3517380 | 未配对 |
| target_verify | AFTER | 123.3964103 | 0.0446723 |
| inference_source_import | BEFORE | 125.1601199 | 未配对 |
| inference_source_import | AFTER | 128.8220326 | 3.6619127 |
| encoder_construct | BEFORE | 129.0551758 | 未配对 |
| encoder_construct | AFTER | 129.6043137 | 0.5491379 |
| checkpoint_load | BEFORE | 129.7847695 | 未配对 |
| checkpoint_load | AFTER | 130.0564275 | 0.2716580 |
| checkpoint_encoder_hash | BEFORE | 130.1691835 | 未配对 |
| checkpoint_encoder_hash | AFTER | 228.1866858 | 98.0175023 |
| model_state_load | BEFORE | 228.3104987 | 未配对 |
| model_state_load | AFTER | 228.3562711 | 0.0457724 |
| model_cuda_transfer | BEFORE | 228.7091656 | 未配对 |
| model_cuda_transfer | AFTER | 229.1408706 | 0.4317050 |

本次parent错误按原顺序保留：

- parent_model_init_execution：ReferenceError / Original inclusive 240-second initialization and owner budgets
- parent_final_clock：ReferenceError / Original initialization deadline includes cleanup observations

未配对区间只表示最后已保存观察，不记为已完成hash/load/CUDA耗时。单次结果没有受控配对，不写为GPU速度改善、唯一慢因或质量提升；旧E211期限FAIL、旧合并阶段含义及未知字段保持，不用本轮精确phase回填旧观察。

## 原资源停止和证据保护

parent保存310个debug事件（normal=280、cleanup=30）。角色账本complete=false，first_failure=null。原Job停止记录为{"attempted": true, "borrowed_original_job_handle": 564, "original_sample": {"backend": "WINDOWS_QPC_RAW_V1", "boot_id": "6ecacc1b-7c09-5d9b-9564-aff8ab131658", "frequency_hz": 10000000, "host_id": "26a00d83be571d5af2587624ddee0bea7377011f9653c2745969377d1a6cf51d", "tick": 1204466336510}, "returned": true}；原held等待11次，返回[258, 258, 258, 258, 258, 258, 258, 258, 258, 0, 0]、timeout_ms=[0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 0]，LastError均为返回时观察值0、无异常、无续期，并逐次绑定原QPC/monotonic清理期限。held终态signaled=true，清理EXIT=2。

内外两Job均空且原CloseHandle检查成功，两Popen原八段物理关闭账无首/次关闭失败，cleanup failure_facts均空。内层峰值观测树RSS=1886330880字节，外层=1915125760字节。worker_done存在=false，actual_model_initialized=unknown、实际forward_calls=unknown、CUDA缓存回收验证=unknown；进程/句柄关闭不能代替缺失模型对象finally或CUDA终态。

当前可执行闭包61文件/1397719字节；原128源码/16MiB输入上限保持。旧E211的61源码及原E210的128源码纳入历史raw保护，[357件/19189726字节保护基线](../../logs/e212_hash_guard_model_init_20261012/preservation_baseline_v1.json)含旧失败归档和不可变R053，raw SHA及五项身份保持。原8运行时文件按原四项身份和raw SHA复核；额外Python subprocess.py按原五项身份/raw SHA单独保护，不扩充框架/ABI闭包认证。R049至R053和正式正文88504字节及原SHA保持；七索引以新R054接续。

## 与论文主线及下一项

本轮推进真实模型执行前提和停止取证，为完整50步reference、25/50同条件零更新成本及全梯度复核提供执行基础。补GPU迁移后置门、loaded-model state_hash及终核的分段观察，并对剩余完整资源检查做有界CPU分项计时；保留原否决后，再冻结新协议取得原预算初始化正例。 不自动重跑本轮或提高原预算。

quality=NOT_EVALUATED、formal_margin=NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training_admission=NO_GO。工作台严格检查仍有原27开放任务和缺失致谢；本轮归档不能写为论文整体PASS。
