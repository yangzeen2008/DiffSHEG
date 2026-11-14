# R-2026-09-25-053：正式训练器时序公式与E-073镜像的动态逐值核对

## 运行前冻结

E-073为避免完整训练器模块的重型依赖导入，按源码镜像了正式手势/表情时序损失；其梯度风险判断仍缺动态逐值核对。本轮只做CPU合成输入核验，不加载checkpoint、模型、train/validation缓存或候选输出。以`ast`从**当前磁盘训练器源码**抽取`DDPMTrainer_beat.backward_G`及所依赖方法，共8个类内方法，实际执行这些方法；其余全局函数从当前轻量工具模块直接导入。不得用重新手写的“训练器参照”冒充此核对。输入为batch4×34帧×192维、141轴角+51表情、20已知/14自由、噪声前缀，设置非平凡的手臂/小臂、尾部、边界和表情权重，使七项正式时序分支全部激活。

预先固定2个随机种`1207/3059`×`t=.02/.22/.80`共6格；同格由训练器方法和E-073 `formal_temporal_terms`分别作用于**同一**`x0`、`x̂0`、mask、统计量。七项时序标量及对`x̂0`完整输出梯度均须有限，逐项`torch.testing.assert_close(rtol=1e−5, atol=1e−6)`；主FM损失也按E-073镜像与`backward_G`核对。任一失败即STOP，保留失败项/最大差，不以放宽容差修饰。另核对已知20帧梯度全零、自由14帧至少一处非零；CPU图总墙钟≤120秒。无优化器、权重、模型、缓存或验证读取；成功也仅证明被测公式和梯度在此合成支持域吻合，**不证明E-073真模型参数梯度或闭环质量**。

## 结果

首次运行因脚本未把仓库根目录加入`sys.path`，导入前失败，无结果文件；第二次直接导入`datasets`包触发完整`BeatDataset`依赖栈，单核长等待且首格未开始，已停止。随后用仅指向`datasets`子模块路径的临时模块壳加载`rotation_converter`和关节布局，不执行重型`datasets/__init__.py`。第三次已进入首格，但AST测试夹具漏提取E-073镜像模块的`EXPRESSION_TERMS`常量，记录[`STOP`原始JSON](../../bvh_output/root_motion_validation/principal_v5_temporalA/formal_temporal_mirror_parity.json)；这只是夹具`NameError`，**不是损失值失配**。修正夹具后改写入独立v2路径，保留原STOP证据。

[v2完整逐格JSON](../../bvh_output/root_motion_validation/principal_v5_temporalA/formal_temporal_mirror_parity_v2.json)由[CPU只读脚本](../../assets/audit_v5_formal_temporal_mirror_parity.py)生成，状态`MATCHED_SYNTHETIC_TEMPORAL_FORMULA_ONLY`：`2种×3t=6`格全部完成，7项正式时序标量与对`x̂0`的完整输出梯度逐项最大绝对差均为**0**；主FM标量差也为**0**。每项已知20帧输出梯度为零、自由14帧至少一处非零；六格满足预定`rtol=1e−5, atol=1e−6`，实际逐值完全相同。进入`main`后的CPU方法计算墙钟`0.548秒≤120秒`（不含Python/Torch导入）。训练器源码哈希与E-073一致：`f1031670b05043a06773a84b680ae143ab99b00c5e247453418649f21f395524`；E-073镜像源码哈希回读也与JSON一致。未加载模型、checkpoint、任何数据缓存或候选输出；无优化器或权重修改。

**解释边界**：这里实际执行了当前训练器类内`backward_G`、SO(3)转换、掩码/加权等8个AST提取的方法体，不是重新手写参照；相关全局工具函数也从当前源码模块加载。它消除了E-073**公式镜像在被测条件化batch4和权重分支**上的动态逐值疑问，因此E-073的同前向梯度方向/范数风险解释无需因此撤回。但本轮只有两组合成张量，未再跑真实E4参数梯度、无条件20%样本、训练更新或闭环推理；不能宣称新低频目标有效或放行一步优化器/五轮训练。R-017/R-052保真门槛与E-066/E-069阻断继续有效。
