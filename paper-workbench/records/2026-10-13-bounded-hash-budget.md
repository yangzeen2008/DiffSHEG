# 哈希预算检查修复与旧测试迁移遗漏

日期：2026-10-13；E-243；D-197；R-2026-10-13-086。

新增有界轻量内部检查：相同注册worker、原QPC域与240秒期限、typed STOP、Job归属、RSS和导出上限持续检查；关键操作边界保留完整源/runtime、owner/worker身份校验。材料完整raw SHA、Tensor哈希算法与目标encoder SHA均未改变。关闭原Popen前新增Windows信号等待，使用调用方原两秒共享清理期限，不续期。

五个真实加载端正常通过，mock callbacks=0。原54项中53通过、1失败：旧清理fixture的封闭导入表不认识新reference_support模块；原IO12通过。整体FAILED_CURRENT_NATIVE_ENTRY_WIRING_CPU_ONLY，未暂存Native协议、未启动GPU/模型。记录保存于[实际结果](../../logs/e243_bounded_hash_cpu_20261013/actual_outcome_v1.json)和[原控制stderr](../../logs/e243_bounded_hash_cpu_20261013/controls_stderr_v1.txt)。该失败不证明真实Windows等待实现失败，也不能升级为PASS。

下一代仅迁移原有fixture导入接线，不增加用例；继续真实模型初始化。作者自检、independent_review=false；quality NOT_EVALUATED、formal NOT_SET、梯度0/2、训练NO_GO。此前E242真实超时和句柄关闭失败原件保留。
