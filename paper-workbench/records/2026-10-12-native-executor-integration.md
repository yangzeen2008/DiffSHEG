# 原生执行器接线与独立fixture修复诊断

日期：2026-10-12；实验：E-228；决策：D-182；记录：R-2026-10-12-071。

E228已接入canonical16/loader17、受控Job构造恢复和owner STOP；首轮79项CPU尝试中72通过、1失败、6错误。独立修复版7项诊断一次通过，原main50仍FAIL，不能拼接43+7或授予完整准入。 原[实际结果](../../logs/e228_native_executor_integration_cpu_20261012/actual_outcome_v1.json)保持FAIL_CURRENT_NATIVE_EXECUTOR_INTEGRATION_CPU_CONTROLS；修复[实际结果](../../logs/e228_native_executor_fixture_repair_cpu_20261012/actual_outcome_v1.json)为PASS_SEVEN_FIXTURE_REPAIR_DIAGNOSTICS_ONLY。两个保存事实经各自独立审查，修复closed10已完成；首轮失败归档closed30须待本次文档独审，不采用success32合同。

## 执行器与资源边界

新canonical16/loader17已把CPU基线resolver、[custody4](../../assets/development_sampling_native_custody_v4.py)、[owner STOP2](../../assets/development_sampling_owned_stop_v2.py)、debug3/observer2接入源链。源码路径要求outer与inner各用冻结owned Job factory；构造首异常按对象身份一次领取cleanup-only对象，不能取得正常NativeJob权限。checked CloseHandle仅在真实返回非零BOOL且完整receipt相符后映射旧checked字段，未观察或失败不升为closed。outer取消先校核原held parent身份再写metadata intent，立即进入原finally；真实parent owner按同context发行五字段STOP。intent本身不授执行权，不新增等待或清理预算。

当轮ACT=false，原生入口保持拒绝；没有实际Job创建、STOP发行、worker启动、模型forward/backward或GPU查询。这些接线与scripted CPU控制不构成物理资源释放、真实Native可运行性或预算成本证据。材料16项仅stat声明，runtime8与NVML文件是CPU文件预检，不是目标GPU/NVML query或shutdown实测。

## 首轮失败与独立修复

原50项完整CPU控制只保存43项完成facts、1 FAIL、6 ERROR；producer IO12与组件17分别PASS，因此首轮79尝试为72ok/1FAIL/6ERROR/0skip。[原raw控制](../../logs/e228_native_executor_integration_cpu_20261012/controls_stderr_v1.txt)及[失败事实独审](../../logs/e228_native_executor_integration_cpu_20261012/actual_independent_review_v1.json)保持原SHA。六ERROR来自脚本import闭包未提供observer2别名；mixed-version负例沿用旧v15字符串，对当前v16没有产生变更，loader第二分支也未到达。原失败收尾标记reconcile_consumed已保存一次；success reconcile与producer stage未执行，未产生stage原件。

修复仅新增[7项诊断](../../tests/regression/development_sampling_native_executor_fixture_repair_v1_checks.py)及独立CPU driver，补脚本observer2别名、从实际relative角色路径显式16→15/17→16并先断言发生变更。六guard方法算法保持原件，SOURCE/DRIVER/OUT仍指原冻结对象。修复7/0F0E0skip逐名facts及raw terminal一致；[独立保存审查](../../logs/e228_native_executor_fixture_repair_cpu_20261012/actual_independent_review_v1.json)和[closed10](../../logs/e228_native_executor_fixture_repair_cpu_20261012/final_receipt_v1.json)只证明七个指定fixture前沿可验，不是原50重跑通过、完整79通过或当前完整Native准入。

## 保全与论文关系

原冻结77源/1821749字节、Native静态图72源，保护H897/38996848字节；修复冻结79源/1867434字节，保护H937/40601314字节。128源、每源1MiB、总源16MiB、输出32MiB及1MiB reserve均保持；正式正文88504字节原SHA、旧记录与两个历史集raw/五字段身份保持。原failureclose30和修复closed10分开保存，原失败不被新7项替换。

这轮是论文同条件计算成本测量的工程准备：保证后续零更新测量能够追踪真实进程、停止路径与资源所有权，避免把未完成/失控运行算成有效成本。没有新增GPU耗时、梯度等价、模型质量或论文效果结果；工程控制成功只能支撑测量流程，不能支撑采样加速或联合质量结论。

只新增R071和七mutable索引；CLI update/status/check --strict各一次，三份raw命令回执及其bindings嵌入workbench_check。27开放任务与缺失致谢保持，完成记录变为27 open/208 done/290 Markdown。行政归档不重跑任何controls，也不调用原失败driver的success archive。

下一步先在新协议与命名空间完成独立完整CPU准入，再经审查执行有界零forward初始化正例；保原900/240/外270秒与共享2秒cleanup期限。之后仍待完整50步reference、25/50同条件GPU成本与两组梯度复核。quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO，不自动启用GPU或训练。
