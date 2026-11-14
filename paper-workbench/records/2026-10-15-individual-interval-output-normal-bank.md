# 逐区域活动区间算子和真实输出梯度文件完成

R-2026-10-15-005 / E-310 / D-258 / C-056。实现原42个物理能量及84个区间右端，实际保存轨迹上的42输出VJP完成。168固定微扰全部通过，19个合法区域也有非零法向；新GPU、模型参数VJP、求解及更新0。

## 已验证部分

与E305原完整参数回传的普通/检查点提交输出逐值一致，固定种子/B1/原拒绝点保持。42×11520输出坐标完整保存，组/支持之外的梯度严格0。14表情区域全部161280坐标与解析公式核对，最大差2.17e-19。独立NumPy/SciPy的168方向导数最大差4.92e-13。42法向重建六组真实GPU已存输出梯度，最大差8.67e-19；不是新GPU或模型参数实测。

CPU审核2.766秒、峰RSS587.3MiB，无CUDA初始化。输入加载在真实锚点核对全部483840坐标，差0。原生torch.autograd.grad参数回传接口已实现，当前只源码检查、未在原模型调用。CPU初版的表情解析checker将27通道tuple用于1D NumPy索引而退出；r2只改显式list，旧源码/消费/失败记录保持，物理算子及固定科学规则均未改。[原CPU失败](../../logs/e310_individual_intervals_20261015/failure_receipt_v1.json)。

## 下一具体条件

先实测预先固定单个完整/局部区域的实际参数回传与成本，不自动启动42图。每图156042224坐标、1.248GB，全部42图固定导出量52430187264字节（约52.43GB）；新实际耗时UNKNOWN，不能按旧六图线性外推。输出q非零不保证模型Jᵀq非零，当前有动作锚点的结果不外推静止轨迹。完整源/当前条件/生成历史图、参数数值方向、552参数完整文件与资源STOP必须独立验收；新执行还需具体资源协议和授权，旧质量STOP保持。

交付：[新论文4.14及5章](../../article/thesis_draft_2026-10-15_individual_interval_normals.md)、[42输出梯度及复核](../../logs/e310_individual_intervals_20261015_r2/review_v1.json)、[真实锚点梯度输入清单](../../logs/e310_individual_intervals_20261015_r2/output_normal_bank_manifest_v1.json)、[输入加载及反向源码检查](../../logs/e310_individual_intervals_20261015_r2/bank_review_v1.json)、[下一参数/资源要求](../../logs/e310_individual_intervals_20261015_r2/next_parameter_requirements_v1.json)。
