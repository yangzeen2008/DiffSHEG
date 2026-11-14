# C-010：真实零更新验收已尝试，依赖临时目录处技术STOP

本轮按[固定准备](2026-11-02-c010-auxiliary-bundle-zero-acceptance-preparation.md)执行了**一次**独立owner。结果是STOP，不是PASS：SciPy依赖初始化调用tempfile.mkstemp时，默认候选临时目录位于本次输出目录之外，被已配置的写入边界拒绝。**未进入父模型构造/恢复；实际模型根前向、loss图、反向/VJP、更新、采样、评分和checkpoint写入全部0，真实载荷打开列表为空。** 未自动重试。

## 发生位置与原因

[完整工作进程输出](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102/worker_output_v1.txt)给出的主调用链：

归档trainer导入 → datasets.beat → sklearn → scipy.stats → scipy.stats._unuran → scipy._lib.messagestream → tempfile.mkstemp → tempfile._get_default_tempdir → os.open → 验收audit拒绝目录外写入。

主错误为RuntimeError: Writes restricted to owned acceptance directory。原owner环境只设置了CUDA、nonce和离线选项，**没有把TMPDIR/TEMP/TMP或已缓存的tempfile.tempdir路由到受控输出目录**。这属于本验收入口的临时文件配置缺口，不是FM抖动、模型恢复失败或九项/四项目标不匹配的证据。

只读检查Python3.9的tempfile源码确认：默认目录选择依次考虑TMPDIR/TEMP/TMP、系统候选及当前目录，并通过创建临时文件试写。写入拦截消息没有保存具体尝试文件名，故不补造本轮被拒绝的精确临时路径。后续remove(None)出现在SciPy MessageStream析构清理栈；不能将其另作独立依赖版本错误或据此重装SciPy。

## 实际计数与回收

| 项目 | 本轮实际 |
|---|---:|
| owner / worker启动 | 各1次 |
| 原归档源码提取并按原hash核对 | 53份Python文件 |
| 模型根前向 / loss图 | 0 / 0 |
| 反向、VJP、优化器更新 | 全0 |
| 采样、评分、checkpoint写入 | 全0 |
| 真实权重/数组载荷打开 | 0，worker记录列表为空 |
| 自动重试 / 旧测试重跑 | 0 / 0 |

[worker收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102/worker_result_v1.json)记录约7.906秒；[owner收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102/owner_result_v1.json)记录约9.016秒、child_returncode=1，实际Python命令墙时约9.51秒。时间对应本次失败位置，不能作为完整恢复/前向验收吞吐。

owner记录的12948、2576、2800三个所属PID均已退出。随后只读GPU查询为已用1102 MiB、空闲10896 MiB，回到约1.1 GiB的既有背景占用；不声称整张GPU空闲。worker在到达导入阶段前已取得CUDA RNG状态，因此不能沿用准备阶段“CUDA未初始化”的说法；这不等于模型已恢复。此次未保存RSS或CUDA精确峰值，不补造峰值数字。

原执行入口、真实后端、准备组件、禁用训练规格及冻结产物hash保持；本运行目录未生成NPY/NPZ/TAR/PT/PTH模型或动作产物。原owner_token、worker输出、结果及STOP_REQUESTED全部保留，未改名、清空或覆盖。真实训练run未被调用，LIVE_BACKEND_ENABLED保持False。

## 当前结论与下一范围

真实父点/Adam/RNG往返、两支原九项值一致性和四项选择全部**未评价**，不是“验收失败说明模型坏了”。联合质量决策层及训练准入也未完成，不能启动训练或整面板生成。

下一非训练项只准备**临时目录路由修复**：在新的独立输出目录内预建临时子目录，并在工作进程启动前把TMPDIR/TEMP/TMP路由到那里；必要时在第三方导入前显式设置本进程tempfile.tempdir。保留目录外写入拒绝、只读载荷白名单、数值预算和零更新约束，不修改系统/用户的持久环境，不改SciPy或模型，不扩大权限。本轮不实施第二次真实验收，也不签发重试或创建队列。

[失败分类与保留绑定](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102/failure_analysis_v1.json)、[最终交接](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102/final_handoff_v1.json)。
