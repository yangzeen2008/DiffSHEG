# 原生EMPTY Job清理组件与诊断计时复核

日期：2026-10-12；实验：E-220；决策：D-173；记录：R-2026-10-12-062。

E220新8项CPU控制一次通过，一次真实EMPTY Job组件诊断通过；同一个新EMPTY Job的hard_stop、完整空成员query与checked CloseHandle已观察；scripted clock和ledger fault保持原首因/secondary。83冻结源/602历史保护。 [实际原件](../../logs/e220_native_cleanup_component_20261012/actual_outcome_v1.json)状态=PASS_NATIVE_EMPTY_JOB_CLEANUP_DIAGNOSTIC_ONLY。本轮不启动worker/Popen、Torch、模型或GPU，不读checkpoint payload、sealed输出，不执行优化器更新；native范围限一个新建、未附加process的EMPTY Job。

## 原函数接线与证据范围

[接线计划](../../logs/e220_native_cleanup_component_20261012/integration_plan_v1.json)绑定旧parent的_require/_cleanup_original和原ledger shield三个AST锚点。原cleanup函数体和共享两秒monotonic horizon保持，只在独立显式组件中配一枚CleanupAttempt并调用一次。正常模型执行链、旧owner的240/900秒限制、外层270秒watchdog保持原样；组件自有15秒协作期限，fresh library descriptor的900秒不是旧owner续期。协作门不能中断阻塞API，不是OS watchdog。

同一个新EMPTY Job的hard_stop、完整空成员query与checked CloseHandle已观察；scripted clock和ledger fault保持原首因/secondary。

cleanup clock failure是明确注入的RuntimeError，ledger callback failure是明确注入的OSError；实际Job操作与脚本故障分别标注。expected fault本身保留为first_operation_failure，ledger异常作为secondary，不把错误列表清空来伪装无故障。synthetic debug oracle仅用来走原函数clock-failure→hardstop→drain/exit→empty-query→close顺序，不执行真实debugger、ContinueDebugEvent或PI/Popen释放。

checked_empty_job_closed=true只描述保存完整component中的同一个新EMPTY Job；不证明原E215worker或模型资源停止。Popen释放、真实debug/PI exit、worker释放保持unknown，physical/full-chain release未认证。构造尝试已进入但未返回的Job数量/状态保留unknown；失败不自动重跑或重建替代资源。当前完整返回component=true，保存component partial=0项。

## 有界诊断计时与新CPU控制

[8项新CPU控制](../../tests/regression/development_sampling_native_cleanup_component_v1_checks.py)一次通过，failures/errors/skipped=0；使用source-bound旧函数和fake native/QPC/Job叶，不执行历史suite。normal row cap/start故障在operation前否决；critical cleanup的计时、记录或容量故障单列diagnostic，不阻断原操作及原validator，不重试。原operation/validator异常对象保持，已返回facts在端点/校验否决前保原引用；receipt只保JSON-safe timing metadata，不保native handle对象。

本轮完整成功mixed cleanup span=0.049300ms；外层协作区间=0.041320秒。前者包含实际EMPTY Job操作、脚本clock/ledger故障及原函数/wrapper记录，后者包含setup与返回验证；两个inclusive区间不相加。它们不是纯native API成本、完整worker guard耗时或GPU收益，不乘callback数投影E215成本。计时/记录失败的elapsed保持unknown，完整诊断不能因Job已close而转绿；row与diagnostic failure上限各128，丢弃计数单列。

完整19-stage guard计划尚未整体实现；bootstrap/parent/worker/admission/monitor/target/backend/driver以及inference loader存在九canonical强绑定链。此轮只接独立EMPTY Job组件与timing adapter，未接模型issuer，没有新增entry.sample或完整worker gate，也没有减少原fresh身份/资源否决。E218组合均值未获益的结论保持，本轮CPU基线serial V1+export V2，现有执行链保持原样。

## 原件保全、论文关系与后续

冻结83项目source/1873806字节，7份stdlib raw参考/370111字节，runtime8原raw与字段；[保护基线](../../logs/e220_native_cleanup_component_20261012/preservation_baseline_v1.json)602件/29096682字节原SHA/五身份保持。E219 closed21、79旧source、576历史、R061与更早原件保留；正式正文88504字节/原SHA不变，本轮只接续R062和七mutable索引。[源码独审](../../logs/e220_native_cleanup_component_20261012/source_peer_review_v1.json)与[实际原件独审](../../logs/e220_native_cleanup_component_20261012/actual_independent_review_v1.json)PASS限冻结组件和保存事实，不是full-chain或论文PASS。

本轮把清理记账候选从CPU替身推进到受限真实EMPTY Job的stop/query/checked-close证据。它服务于论文后续零更新成本与梯度复核的执行器准入；不补模型初始化、25/50采样、reference或梯度科学结果。

继续准备完整原生guard分项接线的新版本与调用闭包审计；本轮只有EMPTY Job显式组件，九canonical强绑定链尚未整体迁移，Popen、真实debug/PI释放和worker资源停止仍需独立证据。原240秒内真实模型初始化、完整50步reference、25/50同条件成本及两组完整梯度复核仍待GPU零更新实测。保持CPU基线serial V1+export V2和现有执行链；不自动启动模型/GPU、不延长原期限、不开长训。

E215原240秒失败、无encoder hash AFTER/worker_done保持。quality=NOT_EVALUATED、formal_margin=NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training_admission=NO_GO。原27开放任务和缺失致谢保留。
