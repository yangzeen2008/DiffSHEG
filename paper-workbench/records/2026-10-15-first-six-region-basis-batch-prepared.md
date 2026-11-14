# 首批六个真实逐区域参数基行准备完成

R-2026-10-15-011 / E-314 / D-264。固定左臂六个非恢复区域，原native完整图与状态恢复源码保持，6400场求值/六完整文件/虚拟第七行和21数值复核准备通过。此批实际未运行，新GPU/地图/更新0。

独立CPU在成功GPU资源关闭后核验936253344新参数坐标、156M旧m_left_arm及156M虚拟恢复行。复用已有四点独立物理导数，不产生参数点，不重新求解或训练；虚拟恢复不称直接VJP，未来最坏系数直接对照未完成。

单次请求总预算1800秒，worker1500/监视1530/CPU最多180秒，共同原QPC截止包括所有加载/导出/哈希/停止/复核。原一次Job/STOP/RSS/CUDA/文件上限保持，失败不自动重试，后五批不授权。此前E312单次20分钟授权已消费，需要新的明确首批30分钟范围。原候选质量STOP保持。

证据：[可评审计划](../../logs/e314_first_basis_batch_20261015/EXECUTION_PLAN.md)、[固定协议](../../logs/e314_first_basis_batch_20261015/protocol_v1.json)、[启动前检查](../../logs/e314_first_basis_batch_20261015/prepared_review_v1.json)、[CPU审核计划](../../logs/e314_first_basis_batch_20261015/CPU_review_plan_v1.json)、[已有信息复用结果](../../logs/e313_region_information_20261015/author_review_v1.json)。
