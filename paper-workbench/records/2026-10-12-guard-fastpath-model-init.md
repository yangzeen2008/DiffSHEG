# 高频检查接入原生初始化与Torch导入阶段失败

日期：2026-10-12；实验：E-204；决策：D-157；记录：R-2026-10-12-046。

本轮完成九模块新canonical初始化链，把E203身份计划、进程观察器和E202目录统计接入实际原生执行。六项新CPU控制一次全部通过，独立源码复核通过后，只消费一次实际parent/worker尝试。两轮完整材料核验分别40.8013373和40.6924071秒，共81.4937444秒；条件bank解码阶段完整返回。任务随后在Torch导入阶段触发原单worker成员约束，外层195.7855942秒以FAIL结束。模型初始化正例仍未取得，不能把本轮计为模型质量或GPU采样效率结果。

## 实现与冻结

九个新版本为bootstrap4、parent4、worker4、admission4、actual_model_monitor4、native_gpu_target4、inference_source_loader5、source_bound_model_init_backend4和driver4。五个模型链模块逐字节仅替换明确canonical名称，继续共享同一注册capability和permission对象；worker科学初始化正文仅做相同引用替换。旧版本、旧registry、原E9 initializer、九份模型源码与owned cleanup保持原件。

新bootstrap注册时只编译一次不可变声明计划，每次资源检查仍重新观察源五字段、运行时四字段及目录。父子进程观察使用同一原API与query handle策略读取fresh NT BasicInformation，保留出生、PID、活动、映像、argv和RSS约束；没有fallback或更强权限重开。导出预算采用一次调用内目录首次观测策略，文件仍按原顺序三次新鲜metadata观察；这是明确的新目录观察策略，不是旧重复祖先观测的严格等价或原子快照。

原QPC前后域与单调性、原owner/worker匹配、Job成员、query flags、RSS、STOP、首因失败、完整raw注册与终态复验均保留；每块材料检查没有删除。原900秒/10000 calls/CUDA allocated 2GiB/host 8GiB/导出32MiB不放宽；窄初始化仍240秒/host 4GiB/0 field，外层270秒/10毫秒轮询/2秒清理，不续旧TTL。只在这条显式诊断链接线，默认推理保持原样。

[冻结协议](../../logs/e204_guard_fastpath_model_init_20261012/protocol_v1.json)包含93份源码、2,029,759字节。闭包按实际AST依赖保守展开，也包含CPU负控和原actor对照所需历史链；不能声称完全消除了旧链导入闭包，也不等于实际执行93份源码。原117份源码的身份及raw在prepare时核验，随后放入保护清单；8份原运行时和NVML DLL保持。保护6,909件2,238,853,755字节历史、E203整个归档与R045，正式正文88,504字节及SHA保持。

冻结前修正了Python3.9写文件参数兼容性；独审又指出旧FAIL六文件不能只靠协议字段相等，driver4已补直接原raw、19ok加唯一FAIL、marker、未消费native和旧来源SHA/inode关联。均发生在首次控制前，未覆盖任何已消费结果。

## 一次新控制与实际入口

[模型链三项控制](../../tests/regression/development_sampling_model_init_fastpath_chain_v1_checks.py)和[actor三项控制](../../tests/regression/development_sampling_native_model_init_fastpath_v1_checks.py)覆盖明确改名后的整份raw/AST一致、未注册旧新类型拒绝、同permission、E9只读/0 forward、原加载和清理门、计划编译一次且每轮新鲜检查、观察失败首因与有界回执、导出policy和原预算。六方法一次PASS，failures/errors/skipped均0，内部0.4615652秒。原20项保存有效覆盖只做raw关联，不重跑，原失败套件仍FAIL；aggregate26不表示本轮执行26方法。

[源码同行回执](../../logs/e204_guard_fastpath_model_init_20261012/source_peer_review_v1.json)在执行前独立核对93源码、8运行时、DLL和全部保护raw；随后保存[控制回执](../../logs/e204_guard_fastpath_model_init_20261012/control_receipt_v1.json)与唯一controls/native消费标记。控制阶段没有框架、模型、GPU或原生入口执行。

## 唯一原生结果

[实际回执](../../logs/e204_guard_fastpath_model_init_20261012/actual_outcome_v1.json)为FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT；parent/worker各一次，inner/outer Job各一次，没有自动重试或预算扩展。parent原QPC195.178263秒，外层195.7855942秒；所属树RSS峰值分别356,528,128字节（340.01171875MiB）和387,366,912字节（369.421875MiB）。失败发生在原240秒期限之前，不能写成期限FAIL。

16条原保存阶段事件与协议、manifest、owner nonce、PID和原出生关联通过。下表由原QPC tick差派生，未重新执行任何操作：

| 阶段 | 保存的BEFORE/AFTER | 秒 | 证据范围 |
|---|---|---:|---|
| material_capture | 完整 | 40.8013373 | 完整材料capture及原guard总体 |
| material_recheck_before_init | 完整 | 40.6924071 | 初始化前完整raw复验及guard总体 |
| bank_decode | 完整 | 7.3564503 | bank/card前后raw、真实输入解码与audit复核所在阶段 |
| model_material_read | 完整 | 99.9754171 | 冷模型材料额外复验及Monitor/guard总体 |
| nvml_target | 完整 | 1.3624971 | target callback返回观察，未保存完整终态API/UUID/shutdown回执 |
| torch_import | 只有BEFORE | — | 导入动作入口；是否完整返回未观察 |
| backend_initialized | 只有BEFORE | — | 整体初始化未完成 |

两轮材料核验共81.4937444秒，较E201保存的230.9278849秒更早返回，但来源清单104→93、缓存及现场条件未控制，不能作为严格同比加速实验或论文GPU加速比。model_material_read仍占99.9754171秒，说明完整链剩余检查开销仍明显。阶段存在包含关系，不能把backend_initialized与其子阶段重复相加；这些不是纯磁盘、SHA或GPU kernel耗时。

[只由保存数据派生的摘要](../../logs/e204_guard_fastpath_model_init_20261012/saved_execution_summary_v1.json)同时区分初始与终态事实。[worker_ready](../../logs/e204_guard_fastpath_model_init_20261012/worker_ready_v1.json)确认注册时plan编译尝试/成功各1，首次identity pass为93源加8运行时、21目录加202文件观测，共223次lstat；首次owner/worker两份NT回执返回。parent另保存两份初始进程查询。以上是四份初始返回，不能冒充整个运行末64条或全部显式Open/Close的独立API账。worker_ready时query尚未关闭、terminal_raw_rechecked为false；全程终态计数未知。

parent保存首因为`Only original direct worker in Job`。冻结源码parent4第296行使用`set(members) <= {process.pid}`，其失败可逻辑推断集合含超允许成员；触发时的完整集合、PID、映像、argv、出生与生命周期没有存入回执。因此可以定位成员子集门失败，不能确定新增成员身份，也不能仅凭Torch导入阶段把当次成员归因于cmd、conhost或其他helper。

两层清理均确认Job为空、checked CloseHandle成功；两个原Popen都观察退出码2，并完成8阶段物理关闭、关闭后invalid handle/last_error6，首错/secondary与备用kill均无新增失败。worker_done没有保存，worker finally QUERY关闭、model初始化、实际forward计数、完整NVML终态API及CUDA/model引用释放均UNOBSERVED。合同上限0 field不能替代未知实际计数；实际回执forward_calls为null。初始bank_decode AFTER支持该输入阶段返回，不能扩成科学输出解码或质量结果。

新observer库的owned Close失败保持首因/次错；旧registration临时observer分支仍可能在首个Close失败后再次Close，本轮保持其原AST。这一继承边界和NT回执只保存末64条的上限都已在源码独审披露，不能泛称所有E204资源在所有失败情形均从不重试或都有全程独立关闭账。

## 静态导入候选与下一步

失败后只读排查当前安装源码，没有再次导入Torch或启动子进程。Torch默认`USE_GLOBAL_DEPS=True`路径调用`_load_global_deps()`，Windows判断执行`platform.system()`；Python3.9冷uname路径进入`win32_ver()`，后者调用`_syscmd_ver()`，可经`subprocess.check_output(..., shell=True)`启动版本查询shell。该路径给出可达候选，不能证明它就是本次未保存的Job成员。Windows DLL加载和torch._C也未形成完整ABI闭包。

见[静态导入分支及原文件绑定](../../logs/e204_guard_fastpath_model_init_20261012/static_import_findings_v1.json)及[行号注释修正](../../logs/e204_guard_fastpath_model_init_20261012/static_import_findings_correction_v1.json)。修正只补四处当前源码定位：Torch配置第78行、check_output第424行、run创建Popen第505行、Torch入口导入multiprocessing第1431行；原回执字节保留，静态候选没有升级成实际因果。预热当前platform仍会启动同类shell；直接改私有cache、Torch flag或把未知成员整体放行都不是已核验修复。已安装Python3.10的相关win32_ver路径仍有同类调用，不能直接把换到它当作解决方案。

下一项先做有界CPU导入诊断，保存真实成员集合、PID/birth/映像/argv和退出；在新独立、受审的运行时或明确的CPU启动阶段解决该候选，再冻结新原生版本。现有E204及旧失败不改、不重试，不放宽未知成员门，也不修改现有.venv。仍需在原240秒内取得模型初始化与owned cleanup正例；随后才接fresh完整50 reference、科学Journal/issuer和同条件25/50比较，不能把本轮保存PASS或窄初始化token升级成这些权限。

本轮的论文价值是执行器接线和实际阻塞点定位，尚无新生成动作或质量/效率结论。quality NOT_EVALUATED、formal margin NOT_SET、旧VJP FAIL/完整梯度0/2、训练NO_GO保持；没有参数更新或sealed候选输出读取。

## 保存与归档

[结果独审](../../logs/e204_guard_fastpath_model_init_20261012/actual_independent_review_v1.json)完成175项离线核对，独立复算原阶段、初始快照和两层清理，确认FAILED现场及未知范围；workbench_check_v1.json保存七索引和本记录绑定，outcome_documentation_review_v1.json随后核对最终八文档，final_receipt_v1.json只做原字节归档。工作台复核为27开放/183完成/265 Markdown、正文标记及断链0；缺少致谢和strict退出1仍是原待办。
