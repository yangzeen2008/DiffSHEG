# 后迁移阶段接线与一次原预算模型初始化

日期：2026-10-12；实验：E-215；决策：D-168；记录：R-2026-10-12-057。

E215九canonical接入目录v2与四个后迁移观察；CPU新8+保存42=50通过。唯一原预算初始化outer241.329秒，一次原预算初始化失败，首因和partial观察保持。模型初始化=unknown，实际forward=unknown；两Job空/checked关闭=true、两Popen物理关闭=true。63当前源/448历史保护；成本与完整梯度仍待。 [实际原件](../../logs/e215_observed_model_init_20261012/actual_outcome_v1.json)状态为FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT；parent耗时240.1812330秒。自动重试0、预算扩展false、optimizer_updates=0。实际模型初始化、forward及CUDA终态只由本轮保存worker_done支持；worker_done存在=false，缺失时各项保持unknown。没有采样、sealed输出读取或训练。

## 新canonical接线与控制

[冻结协议](../../logs/e215_observed_model_init_20261012/protocol_v1.json)使用九个新canonical文件，控制有效覆盖50=新8+保存E212的42；[8项新控制](../../tests/regression/development_sampling_observed_init_v1_checks.py)仅执行一次，失败/错误/跳过0。保存42只按原件重联，旧suite失败和旧初始化失败继续保留；没有重跑旧控制或把旧PASS用作当前能力。[源码独审](../../logs/e215_observed_model_init_20261012/source_peer_review_v1.json)与[实际原件独审](../../logs/e215_observed_model_init_20261012/actual_independent_review_v1.json)均已完成PASS；行政整理不重跑任何实验。

目录[export v2](../../assets/development_sampling_export_size_v2.py)接入bootstrap并由parent/worker复用。每file仍依次fresh lstat、fresh stat(follow_symlinks=False)、fresh final stat；目录仅当前调用首用观察，绝无跨调用元数据缓存。优化只共享同walk base的纯词法路径及祖先元组，原walk/拒绝/pending消失规则、raw上限与原句柄机制保持。identity_plan_v1继续保留，identity候选v2未接入。E214归档CPU目录配对14.66%只支持当时组件诊断，不能写为本次GPU收益、减少本次哈希时长的因果证明或模型质量提升。

## 四个新增观察及partial

22名称、44事件、2048字节单行上限保持。四个被替换的旧名称framework_enable、nvml_target、model_construct、terminal_raw_recheck原本均被使用；本轮保留其操作及原门，放弃四个独立旧phase时间。新观察用于CUDA迁移后置门、首次loaded-model snapshot/hash和第二次terminal-model composite，不能写为全部旧观测不变。

| 新阶段 | BEFORE已保存 | AFTER已保存 | 同owner配对秒数 |
|---|---|---|---:|
| model_cuda_postcheck | false | false | unknown |
| model_state_dict_snapshot | false | false | unknown |
| model_state_tensor_hash | false | false | unknown |
| model_terminal_state_hash | false | false | unknown |

model_cuda_postcheck BEFORE/AFTER=false/false；model_state_dict_snapshot BEFORE/AFTER=false/false；model_state_tensor_hash BEFORE/AFTER=false/false；model_terminal_state_hash BEFORE/AFTER=false/false。CUDA迁移AFTER仍写在原action后置门之前；model_cuda_postcheck的BEFORE/AFTER包住该原门。首次snapshot与tensor_hash的AFTER证明对应操作返回，仍在各自action后置门之前；终核仅发composite，第二次完整state_hash返回后发AFTER，后续encoder相等性、readonly、参数/bank及owner终核仍须单独通过。第二次不重复首次snapshot/hash的phase，避免去重把首次事件误作第二次。两次完整内容哈希、原tensor/node遍历、原字节/SHA操作、每原回调一次完整native check及全部前后门保持，不缓存或跳过哈希。

[保存raw派生摘要](../../logs/e215_observed_model_init_20261012/saved_runtime_diagnostic_summary_v1.json)最后保存phase=backend_cleanup BEFORE；最后初始化相关phase=checkpoint_encoder_hash BEFORE。完整材料三段配对合计108.1246644秒，只有全部三段同owner时钟配对存在才求和。未配对只表示已保存边界，不记为已完成hash/模型；未保存阶段不证明操作从未执行。真实tensor/node数、逐回调耗时、完整gate成本及受控GPU成本对照仍未测得。

| 阶段 | 边界 | 原owner秒数 | BEFORE→AFTER秒数 |
|---|---|---:|---:|
| worker_ready | BEFORE | 1.9576452 | 未配对 |
| worker_ready | AFTER | 1.9724936 | 0.0148484 |
| material_capture | BEFORE | 1.9908887 | 未配对 |
| material_capture | AFTER | 45.0424525 | 43.0515638 |
| material_recheck_before_init | BEFORE | 45.1456834 | 未配对 |
| material_recheck_before_init | AFTER | 88.0174820 | 42.8717986 |
| bank_decode | BEFORE | 88.1538512 | 未配对 |
| bank_decode | AFTER | 96.8065945 | 8.6527433 |
| model_material_read | BEFORE | 96.8825474 | 未配对 |
| model_material_read | AFTER | 119.0838494 | 22.2013020 |
| backend_initialized | BEFORE | 119.0861355 | 未配对 |
| torch_import | BEFORE | 122.5087643 | 未配对 |
| torch_import | AFTER | 127.0248592 | 4.5160949 |
| target_verify | BEFORE | 129.5839838 | 未配对 |
| target_verify | AFTER | 129.6428477 | 0.0588639 |
| inference_source_import | BEFORE | 131.4833417 | 未配对 |
| inference_source_import | AFTER | 135.4489192 | 3.9655775 |
| encoder_construct | BEFORE | 135.6966822 | 未配对 |
| encoder_construct | AFTER | 136.2473745 | 0.5506923 |
| checkpoint_load | BEFORE | 136.4609511 | 未配对 |
| checkpoint_load | AFTER | 136.7192436 | 0.2582925 |
| checkpoint_encoder_hash | BEFORE | 136.8407777 | 未配对 |
| backend_cleanup | BEFORE | 240.0019328 | 未配对 |

原错误按保存顺序保留：

- parent_model_init_execution：ReferenceError / Original inclusive 240-second initialization and owner budgets
- parent_final_clock：ReferenceError / Original initialization deadline includes cleanup observations

## 原资源停止、清理与证据保护

原初始化240秒、4GiB观测树RSS、零forward、270秒外层watchdog、900秒原owner以及两条2秒清理期限均未延长。原QPC域/单调、STOP、文件及运行时身份、当前出生/映像/argv、原Job/singleton/query、严格load_state_dict(strict=True)、readonly/eval和拒绝forward hook保持；phase失败只记录观察失败、不阻塞所属清理、不清空原首因或续期。

parent保存debug事件数=316（normal=286、cleanup=30），角色账complete=false，first_failure=null。原Job停止记录={"attempted": true, "borrowed_original_job_handle": 596, "original_sample": {"backend": "WINDOWS_QPC_RAW_V1", "boot_id": "6ecacc1b-7c09-5d9b-9564-aff8ab131658", "frequency_hz": 10000000, "host_id": "26a00d83be571d5af2587624ddee0bea7377011f9653c2745969377d1a6cf51d", "tick": 1249630256880}, "returned": true}；保存held Wait 12次，return_value=[258, 258, 258, 258, 258, 258, 258, 258, 258, 258, 0, 0]、timeout_ms=[0, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 0]、LastError=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]、异常=[None, None, None, None, None, None, None, None, None, None, None, None]、horizon_extended=[False, False, False, False, False, False, False, False, False, False, False, False]，逐次原预算标记保存在摘要；没有Wait原件时不补为已观察。

内/外Job空=true/true、原handle关闭=true/true、CloseHandle检查=true/true；Popen物理关闭=true/true。内/外cleanup失败账=[]/[]。内/外峰值观测树RSS=1857994752/1886998528字节。worker_done存在=false，actual_model_initialized=unknown、实际forward_calls=unknown、CUDA缓存回收验证=unknown。进程/句柄关闭不能补缺失模型finally或CUDA终态，失败原件不会被清理成功覆盖。

当前可执行闭包63文件/1446448字节；128源码/16MiB输入上限保持。[历史保护基线](../../logs/e215_observed_model_init_20261012/preservation_baseline_v1.json)448件/23239843字节，raw SHA及原五字段身份保持，原8运行时仍按原四字段/raw SHA复核。E214首次误审FAIL与独立纠正PASS、E212实际FAIL和R049至R056均保留；正式正文88504字节及原SHA不变。七可变索引用R057接续，行政收尾由独占marker绑定本轮driver/protocol/actual/独审原件。

## 与论文主线及下一项

本轮为真实完整50步reference、25/50同条件零更新成本以及两组完整梯度复核建立可观察执行前提。依据保存的checkpoint_encoder_hash BEFORE边界与原首因，分解该操作及前后完整资源门的CPU成本，保留全部新鲜文件/进程/QPC/STOP/Job/RSS否决和原240秒期限，再冻结新协议取得初始化正例；没有AFTER的阶段不记为哈希完成，不自动重跑本轮。

quality=NOT_EVALUATED、formal_margin=NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training_admission=NO_GO。一次初始化不构成速度、动作质量或梯度等价结果；工作台严格检查仍有原27开放任务和缺失致谢，本轮归档不能写为论文整体PASS。
