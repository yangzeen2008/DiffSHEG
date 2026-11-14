# R-2026-10-13-107：归档真实轨迹的终点梯度隔离

关联 **E-266 / D-218**，承接[真实CFM梯度与BN安全重算](2026-10-13-real-joint-cfm-gradients-and-bn-safe-replay.md)。本轮完成旧失败分项核对、同一真实轨迹的CPU/GPU终点反向隔离及全部原始叶梯度复算。状态为**诊断完成；本地GPU终点坐标等价存在1项失败；原完整RK4组合门仍未通过**。没有加载研究checkpoint、运行学习网络、新增参数VJP、优化器更新或封存输出读取。

## 原失败属于哪一段

重新核验E163归档的diagnostic/manifest/协议与先前全布局review关联。原Scott26/144123/cold_start有四活动窗、60个独占提交帧，552个参数张量共156042224坐标。原CFM的original_total梯度、normal/checkpoint输出、两路径generated/entry、B1、CFM标量、八终点标量、field counts和状态恢复均通过；失败是weighted rollout VJP与派生total。

先前完整CPU分量review的weighted原门超差154961坐标、416参数，保留原rtol1e−4/atol1e−6、原fresh参考及其负终态。本轮仅核验其绑定与摘要，不重新读取7.5GB全部参数梯度或冒充新全布局GPU复跑。E265的BN隔离修复解决train重算状态副作用；旧E163的B1本已相同，不能把该修复称为旧联合门失败的解释。

## 隔离检查使用了什么真实内容

使用旧E163保存的combined/reference generated数组，SHA均为`629c04815416f4b417cc69b6cc9b164bb47935de21a9671e74e14c9ee647cb72`，shape1×60×192、float32，两份逐值相同。GT/统计来自原冻结E161输入包，保持Scott26/source0、score0:60的对应，不用新四来源输入替换它。

原`compute_rollout_objectives`和旋转/关节/表达布局源码哈希与旧协议一致。把该真实输出当可微叶张量，在CPU及本机4070 SUPER分别计算原8项终点损失，然后比较：一次联合加权VJP；8项分别VJP后在CPU按固定顺序float32 alpha-add累加。每项系数仍0.125，属于原工程配方，未选择新的正式训练lambda。

每设备执行9次**输出叶张量VJP**，不经过生成网络，也不是156M参数VJP。两个独立进程共18次叶VJP、0次模型调用。没有模拟轨迹或模拟模型替代此诊断。原始8项/联合/参考梯度全部导出，每设备10个数组、11520坐标/数组。

## 具体数值结果

| 设备 | 比较坐标 | 逐位/逐值不同坐标 | 超原描述性容差坐标 | 全局最大绝对差 |
|---|---:|---:|---:|---:|
| cpu | 11520 | 8876 | 0 | 0.0006103515625 |
| gpu | 11520 | 8792 | 1 | 0.00048828125 |

两路径的本地8项标量均相同。GPU重算8项标量与旧远端GPU记录逐值相同；CPU的高阶项存在少量跨设备数值变化，例如gesture jerk差0.0625、face jerk差0.015625，完整8项保留。CPU并不是旧GPU路径的逐位参照。

GPU唯一超差为flat index4497，即**零基frame23、标准化通道81、LArm1的x轴角通道**。参考梯度-0.0259020626545，联合VJP梯度-0.0258923768997；差9.685754776e-06，原描述性允许差3.59020626545e-06。这是损失对标准化轴角输出的导数差，不是姿态角误差或感知质量分数。属于手势8460坐标；面部3060坐标均在容差内。

在这同一输出上，等价差异已经在进入网络参数反向之前出现，缩小了需要检查的计算范围。它不说明原154961个参数失败均由此1个坐标造成，也不能排除网络反向自身的float32分配/累加差异。叶张量和网络参数采用相同数值容差作描述，也不使两者验收对象等价。

该点8终点间末端贡献的抵消倍率（加权绝对贡献和/参考绝对值）约1.000368072，仅为本点观察；不据此解释共享旋转/时间算子内部的抵消、判断精确数学导数或选择权重。

## 全量原始数组与训练分支桥接

作者在独立CPU进程重读两设备全部20数组，核对形状/dtype/有限值，按固定顺序重新构造参考，11520坐标均逐位复现；另以float64计算差和原容差，重得CPU0/GPU1超差及8876/8792逐位不同坐标。原始数组可供后续复核；当前属于作者自检，不声称新增独立审查。

新四来源bank与旧E161bank的AA mean/std、face mean/std四组统计逐位一致，原CFM factory、trainer.forward/backward_G、FM、前缀及恢复源码也与旧绑定一致，补充sem可按原字段契约组装。但两种batch不同：

| 契约 | 原E163 original_total | E264/E265近期检查 |
|---|---|---|
| batch | 同一Scott26四连续窗0–3 | 四不同训练来源的各自第一窗 |
| 条件 | 原trainer自动0.2 cold/0.8 GT-known随机混合 | cold/known20两种显式诊断极端 |
| RNG种子 | 1144123 | 263123 |
| 原始sem | 有，原bank字段 | 有，E263补充字段 |

因此近期完整CFM检查是额外的真实源/状态证据，不能冒充旧batch replay或把它的2/2计为原cold_start/self_history滚动组合2/2。[桥接回执](../../logs/e266_saved_endpoint_vjps_20261013/training_branch_bridge_v1.json)保留具体shape、speaker ID和相同统计。

## 成本、资源与下一项

CPU/GPU两进程外层5.579秒，树RSS峰值1086017536字节；GPU阶段最高allocated121.975MiB。冻结owner180秒、worker60秒、watchdog75秒、RSS2GiB、allocator512MiB、输出8MiB。原Windows Job/QPC/RSS监督及STOP机制复用，原Popen/Job均关闭、Job为空。计时含目标指标的前向和CPU梯度复制，不是网络训练吞吐；固定顺序首调用开销也不作单VJP加速结论。RSS/CUDA边界不冒称OS硬物理隔离。

下一项是仍在同一归档轨迹上，把真实共享中间量依次设为叶：物理旋转矩阵/面部系数，再到局部角速度。用原生产helper、支持和归约公式保持8项标量不变，对全部时间/关节/通道比较联合和分项反向，区分数值差异在何处出现。设计见[共享算子分段](../../logs/e266_saved_endpoint_vjps_20261013/next_shared_operator_cut_design_v1.json)，目前尚未实现/执行；不挑选该1个失败坐标代替全范围检查。

原完整RK4两例仍0/2，quality NOT_EVALUATED、训练NO_GO、默认RK4/50，论文正文未改。原件：[冻结协议](../../logs/e266_saved_endpoint_vjps_20261013/protocol_v1.json)、[CPU/GPU真实终态](../../logs/e266_saved_endpoint_vjps_20261013/actual_outcome_v1.json)、[CPU全部叶梯度](../../logs/e266_saved_endpoint_vjps_20261013/cpu_leaf_gradients_v1.npz)、[GPU全部叶梯度](../../logs/e266_saved_endpoint_vjps_20261013/gpu_leaf_gradients_v1.npz)、[全量作者复核](../../logs/e266_saved_endpoint_vjps_20261013/author_review_v1.json)、[原CFM源函数行号](../../logs/e266_saved_endpoint_vjps_20261013/source_bridge_evidence_v1.json)。
