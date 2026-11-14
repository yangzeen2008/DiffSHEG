# C-010：临时目录路由修复及CPU验证完成，未重跑真实验收

针对[上一次依赖初始化STOP](2026-11-02-c010-auxiliary-bundle-zero-acceptance-stop.md)，新增独立[v2入口](../../assets/c010_auxiliary_bundle_zero_acceptance_v2.py)。本轮只执行v2 prepare和一个CPU临时目录/依赖检查，**没有启动v2真实owner/worker，没有恢复模型、读取研究载荷、训练或评分**。原v1入口、计划、失败目录、STOP及所有原始输出保持。

## 修复内容

- owner在未来新的独立输出目录内预建temporary子目录，把TMPDIR/TEMP/TMP放入传给子进程的环境字典，先于子进程解释器启动生效。没有修改用户或系统持久环境，也不修改父进程全局环境。
- worker在数值/第三方依赖导入前核对三项环境路径，显式设置本进程tempfile.tempdir，并验证缓存临时目录与受控子目录一致。这样也覆盖tempfile已缓存目录的情况。
- 写入边界仍是本次输出目录，读取载荷白名单和网络限制不变。拒绝写入时增加实际路径到错误消息，便于之后定位；没有放开系统临时目录、依赖缓存或其它目录写入。
- v2使用独立准备/实际运行路径，不覆盖v1。未来owner必须先验证CPU探测结果、v2源码hash及原不可变失败产物；没有自动重试、删除STOP或重用旧目录。活动状态页可更新，未将其误作冻结实验输入。

原单窗one_arm及ZeroOnlyBackend隔离类的归一化AST与v1完全相同，其余通用helper也相同；输入、限额与scientific scope直接复制原计划并核对相等。真实训练后端与禁用训练规格hash不变。

## 本轮真正执行的检查

[CPU检查入口](../../assets/check_c010_owned_temp_routing_v2.py)在独立CPU子进程内使用v2的实际临时目录helper，导入本机SciPy1.13.1的scipy.stats和原报错涉及的unuran_wrapper。

[结果](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102_v2/temp_routing_probe_CPU/result_v1.json)为PASS_SCIPY_OWNED_TEMP_ROUTE_ONLY：

| 检查 | 实际结果 |
|---|---|
| SciPy初始化临时文件 | 观察到1次创建写入，位于受控temporary子目录 |
| tempfile缓存目录 | 先给出已缓存的外部候选，再按修复覆盖，验证受控目录生效 |
| 临时文件读写往返 | 受控目录内成功 |
| 目录外写入负检查 | 审计拒绝，文件未创建；探测目标为准备目录内、probe根之外的专用文件，并未试写系统临时目录 |
| Torch/模型/训练器/数据集 | 均未导入 |
| 研究权重/动作/标签/统计数组载荷 | 未读取，库内额外数组资源读取列表也为空 |
| 原失败和旧测试 | 未重演原失败，未重跑12/9项或旧研究 |

探测owner计时约1.219秒，采样进程树主存峰87183360字节（约83.1 MiB）；CPU探测自身限30秒/1 GiB，不涉及GPU。父进程TMPDIR/TEMP/TMP前后相同。此检查验证修复与原写入约束能够共存，**不是完整归档trainer依赖链或真实恢复通过证明**。

新增[固定v2计划](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102_v2/plan_v1.json)、[CPU探测绑定](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102_v2/temp_probe_ready_v1.json)、[差异与保留核对](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102_v2/revision_readback_v1.json)。实际v2真实输出目录尚未创建，owner token未签发，无后台队列。

## 保留限额与下一项

仍为E9/Adam1510、已开放索引0、两臂各一次前向/loss图；原GT桥和随机流、原九项值比较与四项选择不改。owner180秒含清理、worker150秒，主存8 GiB，CUDA已分配/保留4/5 GiB；反向、VJP、优化器更新、采样、评分与checkpoint写入上限全0。真实训练run和LIVE_BACKEND_ENABLED保持关闭。

下一非训练项可用v2独立owner执行**一次新的、相同范围的零更新验收**，不重新执行v1。失败保留新STOP与部分收据，不自动重试、调容差或扩大范围；成功也不自动启动训练或质量面板。本轮只完成修复准备，没有第二次真实模型尝试，也没有新增关于FM抖动根因的科学观测。

[最终交接](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102_v2/final_handoff_v1.json)。
