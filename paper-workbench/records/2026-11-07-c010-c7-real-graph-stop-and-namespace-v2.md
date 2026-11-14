# C-010 C7零更新诊断在依赖导入停止；命名空间v2已另存，真实图尚未验证

2026-11-07。承接[合成IO实装验证](2026-11-07-c010-c7-installed-io-fixtures.md)，本轮尝试一次C7专属真实恢复／损失图诊断。**诊断在模型构造前停止，实际前向0、VJP0、参数更新0；不是C7图通过，也不是模型质量失败。** 失败记录保留，三个观察到的进程身份均已退出，没有自动重跑真实诊断。

## 新发现及源码修正

原归档加载器的本地utils白名单只接受utils、准备模块及原后端模块。新C7后端加载损失选择、评价交接等模块后，名单外出现七个辅助模块，旧检查会拒绝。此前源码编译和合成IO检查没有调用这个模型归档加载阶段，因此没有覆盖该问题。

新增[归档命名空间适配](../../assets/c010_c7_archive_namespace_v1.py)，只替换原加载器中allowed赋值的一个表达式，AST遮罩核对其余全部节点一致。九个辅助模块各绑定精确工作区路径和SHA；未知模块仍拒绝，预先加载的神经模块仍拒绝。后续生产utils、模型、trainer和dataset继续从绑定归档解析，未将工作区神经代码混入归档，也未放宽目录、训练或标签许可。

[独立执行后端v2](../../assets/c010_c7_execution_backend_v2.py)使用该适配并保留原LMDB生命周期包装；[独立runtime v2](../../assets/c010_c7_runtime_v2.py)只将worker导入从执行后端v1指向v2，其余分派主体AST一致。所有公开入口和私有child开关仍关闭。新接线声明编译通过，包含22个控制节点；这不等于启动owner、Context或模型。

## 单次真实诊断的实际停止点

[v1诊断脚本](../../assets/verify_c010_c7_real_graph_v1.py)的上限是单次E9父点恢复、已曝光训练bank前16条、1次前向和1次联合VJP，180秒worker／240秒独立协调超时，参数更新0。其单独诊断Harness没有训练循环入口，不开启研究C7训练门；脚本在归档导入完成后才会为Adam.step、trainer.update／step／save、Tensor.backward、autograd.backward及torch.save安装拒绝，本次未到达该安装点或真实恢复。原128微批及两次累积训练循环不属于该检查，不能据此宣称完整训练等价。

本次父进程准入通过，worker观察空闲GPU10465 MiB、可用主存22151008256字节。实际约4.437秒即在归档模型模块的依赖导入中停止。Torch的hipify模块尝试用subprocess探测hipconfig --rocmpath；本机未找到hipconfig，库本来接受FileNotFoundError／PermissionError／NotADirectoryError回退。我添加的子进程审计拒绝使用RuntimeError，超出了该窄异常分支，导致导入中断。

该错误是**诊断防护与依赖导入的兼容性问题**。还没有构造UniDiffuser／trainer或加载E9权重及Adam，更没有读取训练bank、执行前向、损失或梯度。model_unchanged、optimizer_unchanged、RNG_restored等结果为null，表示未到达验证点，不能填true。Torch已导入，CUDA分配和保留峰值均0；这不等于从未查询过GPU或从未建立CUDA上下文。

[worker停止回执](../../logs/c010_C7_real_graph_zero_update_20261107_v1/worker_result_v1.json) · [原始输出](../../logs/c010_C7_real_graph_zero_update_20261107_v1/worker_output_v1.txt) · [全部登记进程退出](../../logs/c010_C7_real_graph_zero_update_20261107_v1/diagnostic_exit_v1.json)。独立协调只处理已观察且创建时间匹配的后代，没有关闭用户应用或其他进程。

## 已完成的CPU兼容性验证

修正方式是继续拒绝所有依赖子进程，抛出库支持的PermissionError。没有放行hipconfig、编译器或任意命令，也没有安装／修改系统依赖。

[独立CPU导入检查](../../assets/verify_c010_c7_dependency_import_v1.py)实际导入本机mmcv1.7.2／Torch2.1.0+cu121成功，一次subprocess.Popen探测在创建前被拒绝；无神经模块导入、无研究载荷读取、CUDA未初始化，模型／VJP／更新均0。[CPU回执](../../logs/c010_C7_dependency_import_CPU_20261107_v1/result_v1.json)及[new seam审阅](../../logs/c010_C7_namespace_revision_CPU_20261107_v2/new_seam_review_v1.json)保留结果和依赖源码绑定。这是新的依赖回退检查，没有重试真实图或重跑旧恢复／评分套件。

## 当前入口与下一步

[新禁用蓝图v2](../../logs/c010_C7_namespace_revision_CPU_20261107_v2/disabled_blueprint_v2.json)另存，绑定新namespace／后端／runtime，并记录停止及CPU兼容性证据；[修正版零更新诊断v2](../../assets/verify_c010_c7_real_graph_v2.py)也另存。v2诊断相对v1仅修改独立输出目录和子进程拒绝异常类型，**本轮没有执行它**。旧蓝图、原诊断脚本、停止目录、源文件及所有质量评分保持。

元数据准备脚本首次因直接执行缺少工作区sys.path而在输出前停止，已补入脚本目录初始化；该CPU错误及修正也留在[preparation_initial_stop](../../logs/c010_C7_namespace_revision_CPU_20261107_v2/preparation_initial_stop_v1.json)。这不涉及真实诊断重试。新蓝图的[完成回执](../../logs/c010_C7_namespace_revision_CPU_20261107_v2/completion_v1.json)单独发布，没有覆写原证据。

下一项仍是修正版的**单次、零更新真实C7状态与损失图验证**：实际匹配四项恢复摘要，确认原九项仍构造且七项进入标量、两项不进入，联合VJP有限且非零，模型／Adam／参数grad及恢复后的RNG保持。当前这些检查尚未到达，不能把源码或CPU导入通过替代它们。完整研究owner／握手／watchdog／STOP／清理仍另未验收；合成IO通过的范围不扩大。

继续遵守暂不追加训练：所有真实执行／训练／评价／就绪标志false，无研究输出根、训练permit或激活身份，队列为空。不追加D组、不自动重试或扩大预算，不重新计算旧30例或改变完整质量门。FM抖动原因、C7收益和训练充分性没有新增科学结论，原A/B收益及退化、默认推理和v3稿保持。
