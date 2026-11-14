# 身份与目录元数据的CPU优化配对

日期：2026-10-12；实验：E-214；决策：D-167；记录：R-2026-10-12-056。

E214新增6项CPU控制通过，一次ABBA配对诊断通过，保存256项观察。identity均值变化2.24%，候选更快26/32块；export_pair均值变化14.66%，候选更快32/32块。保留新鲜元数据读取与拒绝顺序，候选未接执行链；完整原生门与GPU成本未测。 结果来自[一次保存的原始回执](../../logs/e214_metadata_pair_cpu_20261012/cpu_pair_receipt_v1.json)，内部总耗时1.467838秒，当前self RSS峰值24977408字节。没有新GPU/模型/原生worker启动或更新。E212原240秒期限失败、模型/forward/CUDA终态未知仍保持；本轮没有测出原98.0175023秒checkpoint哈希action的tensor/node数、每回调耗时或完整gate因果成本。

## 预声明对照及保存结果

[协议](../../logs/e214_metadata_pair_cpu_20261012/protocol_v1.json)冻结32块，每块依次identity和export_pair，各按baseline→candidate→candidate→baseline顺序观察。共256项，每component/variant各64次；每export_pair仍两次完整新鲜目录统计。没有删去不利样本、预热后重新选样、重试或跨版本复用观察；OS cache未控制。编译setup在总60秒内但不在每组件计时内；协作式self RSS上限512MiB，不能打断阻塞调用，未创建OS watchdog。

| 组件 | 版本 | 次数 | 均值ms | 中位数ms |
|---|---|---:|---:|---:|
| identity | baseline | 64 | 5.485798 | 5.451900 |
| identity | candidate | 64 | 5.362716 | 5.333100 |
| export_pair | baseline | 64 | 5.578450 | 5.565550 |
| export_pair | candidate | 64 | 4.760736 | 4.761750 |

[只由保存raw派生的摘要](../../logs/e214_metadata_pair_cpu_20261012/cpu_pair_summary_v1.json)保存所有已完整组件块的两端baseline均值、两内candidate均值、差值、事实相等标记及候选更快块数；成功时每组件32块，partial按原件数量保存。均值降低比例=(baseline均值−candidate均值)/baseline均值，负值表示候选更慢；ABBA配对用同块观测。通过意味着本轮执行与回执/总字节一致，不自动意味着有稳定性能收益或准许接入生产链。此处比例不能乘旧98秒或写为GPU加速比；归档目录不同于原worker实时出版目录，现场并发及STOP仍未测。

## 保留操作与候选变化

[identity v2](../../assets/development_sampling_identity_plan_v2.py)复用原validated_plan、128源/16MiB上限、exact-type私有注册令牌与声明。只预编译路径字符串、source标签和失败消息，热循环改用os.lstat(str)；每pass仍21目录首用+2×(61源+8runtime)=159次fresh lstat，源五字段、runtime四字段和原plain/拒绝顺序保持。raw_sha256_verified=false，内容SHA只在计时外前后保全。常规冻结CPython3.9 Path.lstat委托普通accessor的os.lstat，底层请求保持；方法级monkeypatch、自定义accessor、trusted-module变异和traceback位置不属等价范围。原观察结果未缓存。

[export v2](../../assets/development_sampling_export_size_v2.py)每个非空walk base仅构造一次absolute Path；第一child的pair成功之后懒构造纯lexical祖先元组给其余普通os.walk叶名共享。元数据仍原Path.lstat、os.stat(follow_symlinks=False)、final Path.stat，原walk顺序、每调用目录first-use、pending FileNotFoundError跳过范围保持；保留原ExportSizeError异常类。空base不增加无用词法处理，不使用scandir缓存stat，不持久缓存目录或file metadata。此处保留的是E212/E213 v1策略，不能称等价于更早重复祖先观察策略；两者都不是原子文件系统快照。

成功全量identity128 passes（每variant64）和export256 fresh passes，档案固定26文件/1897849字节。每个ABBA组件块四份identity check receipt或export两遍字节事实均相等；这不证明时变文件系统期间观察值总是同一瞬时状态。控制使用fake底层记录器核对普通路径、目录/文件symlink/reparse、first/second/final身份替换、缺失/权限错误及pending错误首因；fake测试并非本次真实故障已经发生。

## 预算、证据与论文边界

[new CPU6](../../tests/regression/development_sampling_metadata_pair_v1_checks.py)一次执行通过，失败/错误/跳过0；原E2136/E21242只保留旧回执，没有重跑或扩成新执行权限。计时前后预算沿用E213固定60秒/512MiB sticky首因；后置否决保留操作返回事实/elapsed/partial，export重复失败保留已完成项目。独占consumed marker各1次，没有自动重试、续时或改变默认推理。

冻结69源码/参考（旧65+四份候选/计时/控制），测量仍绑定E21261与原runtime8。保护418件/22634309字节，包括旧395、E213新增源差集、完整19文件归档及不可变R055；raw SHA/五物理字段保持，runtime8仍原四字段/raw SHA。R049至R055与正式正文88504字节及原SHA保持，七可变索引由R056接续。

本轮用于降低后续有界模型初始化检查的Python开销，尚无完整gate、50步reference、25/50同条件成本或两组完整梯度结果。4个后迁移阶段仍未接线；quality NOT_EVALUATED、formal_margin NOT_SET、scientific_completion=false、full_gradient_scientific_completions=0/2、training NO_GO。按本轮证据决定候选取舍，再用新canonical版本接入4个后迁移观察阶段，复核原240秒初始化；不凭本次CPU比例延长期限或宣称GPU收益。


## 独立复核条件纠正与归档路径

[首次独立实际复核](../../logs/e214_metadata_pair_cpu_20261012/actual_independent_review_v1.json)保存为FAIL，原因是审计把runtime load receipt中的profile摘要字符串与protocol的完整profile对象直接比较。原runtime契约明确receipt.profile=profile_sha256(validated profile)；按同一原公式核对摘要一致，[新增完整纠正复核](../../logs/e214_metadata_pair_cpu_20261012/actual_review_addendum_v1.json)通过。原误审记录原样保留，真实CPU计时与六项控制仍为一次PASS，没有重跑或改冻结源。

[审计条件错误说明](../../logs/e214_metadata_pair_cpu_20261012/review_condition_error_v1.json)保存原错误、正确摘要及全部绑定，[修正前记录副本](../../logs/e214_metadata_pair_cpu_20261012/record_before_review_correction_v1.md)保留原R056字节。原workbench_check_v1保存原记录版本，workbench_check_addendum_v1另绑定附本节后的八文档；原update/status/strict命令不重跑。

冻结driver的原--archive要求首次复核v1为PASS，因此本轮不调用这一入口、不覆写误审或修改归档条件。独立文档复核确认误判与纠正后，用单独的行政归档脚本绑定原FAIL、PASS addendum、证据与最终文档；这一调整只整理CPU证据，不发行原生执行、GPU、模型、参考、梯度或训练权限。科学边界与原240秒期限保持。
