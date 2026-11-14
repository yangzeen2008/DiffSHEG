# 当前原生准入定义与50项源码绑定CPU证据

日期：2026-10-12；实验：E-224；决策：D-178；记录：R-2026-10-12-067。

E224 R2收口当前源码导出的新native准入definition与50项fresh CPU proof；prepared且可进入定向actor适配审查，当前actor_loader_compatible=false、can_launch=false，118冻结源/748历史保护。 [保存原件](../../logs/e224_native_admission_contract_cpu_r2_20261012/actual_outcome_v1.json)状态=PASS_CURRENT_NATIVE_PROTOCOL_CPU_ONLY。本轮R2只另存纯协议库、CPU驱动与50项控制；不改E223冻结九canonical v12/loader13，不创建NativeQPC、Job、Popen/worker、Torch、模型或GPU，不读checkpoint payload/sealed输出，不更新优化器、不改默认。

## 当前definition与正向准备判据

[协议计划](../../logs/e224_native_admission_contract_cpu_r2_20261012/integration_plan_v1.json)从当前冻结源码AST提取caps、runtime8、九canonical raw绑定、19stage与22phase/44event/2048字节限制，并从本轮实际test源码提取恰50个具名methods。源码SHA、module/class/name集合、118冻结源和动态active inventory分别严格绑定；CPU artifact namespace与当前actor namespace分离，export policy保留真实actor源码中的namespace。

compile/validate返回prepared与current_contract_valid；saved raw核对正状态CURRENT_PROTOCOL_AND_FRESH50_CPU_PROOF_VALID确认当前50 fresh、0 retained、0failure/error/skip。旧E22250/E22328和历史42仅作保全或反例，不能替代当前具名控制。成功可进入targeted actor adapter review，仍actor_loader_compatible=false、current_native_activation=false、can_launch=false、native_authority_issued=false、capability_issued=false，不发行注册能力，不称完整native协议已可执行。

## 50项CPU控制与保存原件

[当前50项控制](../../tests/regression/development_sampling_current_native_protocol_v2_checks.py)一次执行通过：catalog/sourcecontract10、raw proof8、private capability拒绝8、clock/STOP/guard10、cleanup/completion8、entry/bounds/once6。当前guard函数直接从boot v12原raw抽取，配闭合脚本叶；worker/parent/outer调用当前源码纯seams。历史模块仅提供纯fixture，不重跑旧test methods。private registry负例在native/model访问前拒绝，不测试真实live issuer正例。

E224 V1先前一次执行保存49ok/1ERROR：backend私有构造器实际抛SourceCostError，测试错误期待ValueError；构造已被拒绝，但该method后续receipt/close断言未达，仍unknown。V1三源码及八raw原件不改、不重跑、不写成50通过。R2仅修本方法三项精确异常类型并另绑新命名空间，backend与九actor逻辑不变。

CPU驱动的阶段入口使用模块方式：`.venv/Scripts/python.exe -B -X utf8 -m assets.probe_development_sampling_current_native_protocol_v2 --reconcile`。冻结版本直接按file调用该action时，在ROOT路径安装前import assets，曾报告ModuleNotFoundError；发生在consume/显式metadata IO前，随后模块入口的唯一reconcile成功，并未重复50控制。本轮保留此启动限制，不改冻结源码，也不把它记作原生或模型失败。

新shared verifier对本轮R2真实一次执行保存的stdout/stderr、marker、sourcepeer和receipt完成一致性核对；原始50 unique headers全部ok、单Ran50/单OK、50 CASE_FACTS与protocol catalogue一致。测试中的raw proof变异是受控bytes fixture；其成功不是独立原生调用。所有脚本ticks、假叶计数和CPU harness耗时只说明控制执行，不是完整native API次数、native/GPU成本，也不能投影E215原240秒失败。

## 尚未接线的原生适配与fresh门

源码静态inventory为68项，另有23个dynamic sites与6个unresolved imports；它不是完整live call graph或stdlib/DLL ABI闭包。三个适配点是bootstrap.load、outer.check_sources、outer.run，均adapter_installed=false。现有v12 actor仍用legacy8+42/旧63/schema及旧准备witness；registration前重新核验必须保留，共享准入必须先于任何NativeQPC/Job/Popen。

计划显式保留8个源码fresh门anchor，但fresh_native_observation_performed=false：shell环境、stdlib shell raw、runtime/debug配置、NVML DLL raw与实际target查询、material capture/recheck、kernel32/ntdll/psapi ABI。closed_shell_environment、debug_system_directory、stdlib_shell_source_snapshot、gpu_target_snapshot、target_gpu及外部material raw custody尚需真实fresh绑定；本CPU definition不替代这些检查、不宣称ABI完成。原900/240/外270秒与2秒清理horizon保持。

## 论文与保全边界

冻结118source/2953948字节、保护748件/33242146字节，原SHA/五身份、runtime8与四字段、stdlib7、E215 export31保持；E223 closed20、旧112源/704历史及R066保全，E224 V1三源码/八FAIL原件与49facts保持；E221 V1原7ok/1FAIL和失败后未达assertions保持unknown。正式正文88504字节原SHA不动，本轮仅新增R067与七工作台索引；最终20件闭合归档须在文档独审后保存。

[源码独审](../../logs/e224_native_admission_contract_cpu_r2_20261012/source_peer_review_v1.json)、[保存事实独审](../../logs/e224_native_admission_contract_cpu_r2_20261012/actual_independent_review_v1.json)和[保存摘要](../../logs/e224_native_admission_contract_cpu_r2_20261012/saved_current_native_protocol_summary_v1.json)只支持当前definition与CPU proof。它推进论文零更新执行器的当轮准入准备，尚不提供模型初始化/质量/GPU成本/梯度科学结果。E215原240秒FAIL、quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO保持；现有默认执行链保持原样。

仅推进bootstrap.load、outer.check_sources与outer.run三个适配点的受控源码接线和独审，保留registration前重核及原shell/DLL/runtime/material全部fresh门，另绑定尚未表示的真实输入和完整source/调用闭包。新definition与50 CPU proof尚不是可执行完整native协议；原生能力发行、实际完整原预算零forward正例需下一阶段独立验收，不自动启动native或GPU。之后仍待完整50步reference、25/50同条件GPU成本与两组梯度；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。

原27开放任务与缺失致谢保持。
