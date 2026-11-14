# 完整guard源码闭包、STOP与计时协议的合成复核

日期：2026-10-12；实验：E-219；决策：D-172；记录：R-2026-10-12-061。

E219完成完整guard的source/STOP/timing协议与ledger候选合成证据：新8控和一次8case源绑定合成协议通过；22源码锚点、19分项计时定义；monitor5/hash1是静态调用图，逻辑ticks和fake close不代表真实耗时或物理释放；79源/576历史保护。 [保存原件](../../logs/e219_full_guard_protocol_20261012/cpu_protocol_receipt_v1.json)状态=PASS_SYNTHETIC_FULL_GUARD_PROTOCOL_ONLY。本轮只读绑定源码并使用闭合替身，不构造NativeQPC、WinDLL、真实worker/Job/Handle、Pool或线程；不读checkpoint payload、sealed输出，不执行Torch、模型、GPU或更新器。合成记录绕过live registration，没有复放完整context验证或live-entry terminal gate；本轮只验证所选函数及其替身调用。

## 原检查顺序与边界

[源码闭包](../../logs/e219_full_guard_protocol_20261012/source_call_closure_v1.json)冻结22处函数锚点和原AST摘要，分别记录outer 270秒、parent 240秒/owner 900秒、worker min(owner期限,原240秒)以及共享两秒清理horizon。它是selected函数调用闭包，不是OS API、模块ABI或完整issuer闭包。

worker原序为before-QPC→fresh identity→sys.path→owner/worker观察与出生/argv等值→inJob→singleton budget/member循环→query flags→RSS→export→after-QPC→STOP。singleton成功完整路径若完成W次等待，budget=2W+1，QPC=2W+3，STOP/export各2W+2，member query=W+1；失败前缀不套成功公式。monitor每次普通check最少5次完整worker gate、tensor hash callback最少1次是静态源图计数，不是本轮native调用或真实成本。

STOP只有FileNotFoundError视为缺失；typed owner PID/birth/nonce/stop校验失败照原首因否决。有效STOP保存捕获后保持terminal观察，后续无需再次读取它；这不代表可缓存未观察到STOP。时钟domain或回归失败不提交新trace，deadline失败发生在原样本/trace提交后；首次worker failure字典与monitor保留原exception对象是不同机制。原identity/observer计数和最后64条receipt不是完整API执行日志，上一成功singleton receipt不能当作新失败pass完成。

## 八项合成回放

[8项新CPU控制](../../tests/regression/development_sampling_full_guard_protocol_v1_checks.py)一次通过，失败/错误/跳过0；只执行源绑定函数配闭合fake叶，不重跑旧suite。本轮保存完整case=8/8；returned-before-veto partial=0。意外异常或不闭合facts不能作为完整case，失败不重试、不补case。

| 固定case | 符合预期 | 操作返回 | 保存异常 |
|---|---|---|---|
| success_no_wait | true | true | none |
| success_two_wait | true | true | none |
| typed_stop_budget_veto | true | false | RuntimeError / OWNED_STOP |
| inclusive_deadline_veto | true | false | RuntimeError / Original inclusive model-init deadline expired; never renewed |
| identity_or_birth_veto | true | false | RuntimeError / Original live owner/worker native births/images/argv |
| query_or_resource_veto | true | false | RuntimeError / Original non-inheritable query handle |
| parent_unshielded_ledger_failure | true | false | OSError / synthetic ledger callback failure |
| parent_shielded_ledger_failure | true | true | none |

旧parent在synthetic clock failure之后调用remember，ledger异常可截断cleanup，后续物理事实仍unknown。新[ledger shield候选](../../assets/development_sampling_cleanup_ledger_shield_v1.py)只捕获记账回调失败为secondary，保留original_cleanup_clock的原失败，再按原函数顺序尝试hardstop→debug drain/exit→Popen wait/poll/close→Job empty query/close。旧函数源码、共享两秒期限和默认执行链未修改；新wrapper每token一次原函数调用，禁止重入/重试。替身返回和顺序验证不证明真实Job空或原Handle已checked close；candidate未接线、未采用。

## 后续计时协议与论文关系

[19分项计时定义](../../logs/e219_full_guard_protocol_20261012/timing_protocol_plan_v1.json)只准备perf_counter_ns围绕现有调用端点，不额外调用entry.sample或完整gate；原native QPC descriptor仍是唯一执行期限权威。父span包含子span，不能相加；失败或缺失端点的elapsed保持unknown，已返回facts在后续计时/预算否决之前保存，不补完整sample。这是未接线协议，本轮没有真实native分项耗时，CPU replay harness耗时不乘callback数投影E215成本。

本轮价值是把论文零更新成本/梯度复核的工程准入从抽象限制收敛为可审计的调用顺序、STOP/首因边界和清理候选；不构成模型质量、25/50采样或梯度科学正例。E218局部export改善但组合均值未获益的原结论保持，本轮CPU基线保留serial identity V1+export V2，现有执行链保持原样，不追加同目录microbench或自动采用候选。

冻结79项目source/1785282字节、7份stdlib raw参考/370111字节、runtime8原raw与身份；[保护基线](../../logs/e219_full_guard_protocol_20261012/preservation_baseline_v1.json)576件/28539790字节原SHA/五身份保持，stdlib参考不构成ABI认证。E218闭合19件、75旧source、554历史和R060及更早原件保持。正式正文88504字节/原SHA不变，本轮仅接续R061和七mutable索引。[源码独审](../../logs/e219_full_guard_protocol_20261012/source_peer_review_v1.json)和[实际原件独审](../../logs/e219_full_guard_protocol_20261012/actual_independent_review_v1.json)PASS只表示源码与保存合成事实符合冻结协议。

准备真实原生fullguard分项接线的源码审计与新版本，端点只围绕现有调用，保留原QPC期限、STOP、fresh观察、首因和完整资源否决；清理ledger shield仅为未接线候选，需要独立原生与资源停止复核。后续真实GPU零更新仍需原240秒内初始化正例、完整50步reference、25/50同条件成本及两组梯度复核。本轮不自动启动native/GPU、不延长期限、不开长训。

real_native_guard_measured=false、physical_resource_release_evaluated=false、production_wired=false；E215原240秒失败、无encoder hash AFTER/worker_done保持，不能由本轮替身补成成功。quality=NOT_EVALUATED、formal_margin=NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training_admission=NO_GO。原27开放任务与缺失致谢保留。
