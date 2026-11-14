# 原生候选故障恢复与前置准备证据接线

日期：2026-10-12；实验：E-223；决策：D-177；记录：R-2026-10-12-066。

E223九canonical候选完成故障恢复与前置禁启动接线，新28项合成CPU控制一次通过；E222旧50 raw准备witness核验仍can_launch=false，112冻结源/704历史保护；未发行native协议、未改变默认执行链。 [保存原件](../../logs/e223_native_recovery_cpu_20261012/actual_outcome_v1.json)状态=PASS_NATIVE_RECOVERY_CPU_ONLY。本轮仅冻结新源码、执行新28项合成CPU控制和saved metadata核对，不创建NativeQPC、Job、Popen/worker、Torch、模型或GPU，不读checkpoint payload/sealed输出，不更新优化器。candidate仍staging disabled。

## 源码与故障恢复

[候选计划](../../logs/e223_native_recovery_cpu_20261012/integration_plan_v1.json)绑定bootstrap/parent/worker/admission/monitor/target/backend/outerdriver v12及loader v13。只迁移四演员会与admission固定bootstrap精确类型/注册表断开，因此迁移九canonical；五叶仅17处canonical引用，逆map后raw/whole AST与旧版相同，schema、模型计算、state hash、phase/callback/全部检查门保持。四演员修复故障记录及完成判据，原parent cleanup函数体、240/900/外270秒和原两秒清理horizon保持。

worker独立保存原首因，再调用fallible ledger；ledger或receipt错误保持secondary/unknown，不再决定query ownership，不截断backend close/receipt、monitor receipt、retirement及query before/close/after的后续尝试。body中已spent的close/retirement不在finally重复；queryclose仍依原私有verified registry，无entry先拒绝再触NativeAPI。合成叶的returned查询事实不是实际句柄已释放。

parent终态验证guard_timing闭合25字段/19stage、健康/未知计数、窗口ID与同stage累计elapsed一致性；完整或未知interval不混写，父子inclusive区间不相加。outer首次clock构造/sample纳入真正run所用resource scope，早失败仍调用原cleanup一次，原cause与returned/unknown事实保留；未返回资源的createdcount为None，不能写0。terminal sample只在first已验证时尝试一次，回退/域漂移或更紧floor否决后保已返回sample，不重采样。只用合成callbacks检查这些语义，不证明真实WinDLL/Job/Popen/worker清理完成。

## 旧准备witness与禁启动

bootstrap先安装source-bound assets finder，再导入共享witness；load/registration及outer入口的shared拒绝链在任何NativeQPC/Job/Popen之前。新witness闭合15keys，严格调用原E222 verifier核旧50 raw准备结果与current9源声明；真实只读元数据preparation检查额外核当前9源raw与五身份。旧计划的v11/loader12绑定不改成新版本，不把旧50或历史42计作本轮fresh控制。

成功witness仍metadata_only=true、can_launch=false、native_authority=false，current_candidate_controls_verified=false；原生授权函数对当前metadata无条件拒绝。四native入口保持activation false并在文件读取/资源创建前拒绝。原legacy8+42、旧63与native schema/执行scope仍不兼容；新CPU准备驱动不发native协议、不升级任何capability，也不改变默认链。

[新28项控制](../../tests/regression/development_sampling_native_recovery_v1_checks.py)一次通过，failures/errors/skipped=0：worker12、parent6、outer6及prelaunch4，均为当轮source-bound函数配脚本叶/受控元数据。旧suite只借纯Timer fixture，不调用旧test methods；E222旧50只读raw不重跑。outer相关测试只覆盖resource-scope/terminal callbacks，不声称整run late-publication路径完成。脚本ticks/timers与CPU harness耗时不能作为native/GPU经验成本或投影原240秒失败。

当前动态静态import清单为68项，属于源码import inventory，不是完整live call graph或stdlib/DLL ABI闭包。[计划](../../logs/e223_native_recovery_cpu_20261012/integration_plan_v1.json)列出5类剩余native准入条件：activation关闭、native协议未发行、legacy8+42非当前准入、legacy schema/count不兼容、完整live链/ABI未验证。这是本轮计划归类，不是把E222原8个阻塞简单宣称为已原生验收或8→5解决。

## 原件保全与论文边界

冻结112source/2755940字节，保护704件/31678379字节；原SHA/五身份、runtime8与4字段、stdlib7、E215 export31及正式正文88504字节原SHA保持。E222 closed20、原100源/680历史、R065保全；E221 V1原7ok/1FAIL与失败后未达assertions保持unknown。本轮只新增R066与七mutable工作台索引。

[源码独审](../../logs/e223_native_recovery_cpu_20261012/source_peer_review_v1.json)和[保存事实独审](../../logs/e223_native_recovery_cpu_20261012/actual_independent_review_v1.json)PASS只限候选源码与合成CPU事实，不能作为模型初始化/质量/梯度结果或真实资源释放。论文零更新成本与梯度执行器由此补齐失败收尾和禁启动边界，实际模型初始化、25/50采样成本、reference及完整梯度0/2仍缺；E215原240秒FAIL保持，CPU基线serial identity V1+export V2，当前默认链保持原样。

仍需针对九canonical v12/loader13另立完整native准入协议与当轮source-bound控制闭包，明确legacy8+42、旧63声明、schema/执行scope与native能力发行条件；旧E22250准备证据和本轮28故障控均不能自行授原生权。完成独审后才可另行授权原240/900/外270秒、零forward的完整native正例，不自动启动native或GPU。随后仍待完整50步reference、25/50同条件GPU成本和两组梯度；quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。

quality=NOT_EVALUATED、formal_margin=NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training_admission=NO_GO。原27开放任务与缺失致谢保持。
