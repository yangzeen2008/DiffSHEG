# C-010 固定4096映射候选接入默认关闭v5，实际Dataset边界／组间重置通过

2026-11-06。本轮只接入已经通过原始记录／RSS配对的候选，并验证实际归档Dataset生命周期。没有新训练、模型恢复、反向、生成或评分，没有重跑旧恢复／质量套件。

## 默认关闭接线

新增控制层v5仅更新连接层模块名；连接层v5在原_install_archive完成后，用原已验证工厂包裹归档Dataset，原Dataset文件与数值代码不改。新增_prepare_training_mapping及_restore_parent覆盖：每个A_nine／B_four的原父点恢复之前，先关闭该Dataset现存LMDB环境、将读取计数与周期计数归零，再调用原_restore_parent全部原有行为。

[重置函数](../../assets/c010_lmdb_mapping_arm_reset_v1.py)只改lmdb_env及两个候选计数字段，不碰统计、索引、随机流、模型／优化器、loss或历史输入。原[4096工厂](../../assets/c010_lmdb_mapping_cycle_v1.py)保持原字节摘要不变；达到4096次已完成读取，在下一次读取开始前关闭，事务和先前__getitem__已返回，再由原_get_lmdb_env重开。

三份新源码编译；去除三个新增方法及工厂／重置导入后，连接层AST与v4一致，控制层逆版本替换后逐字一致。父点恢复调用顺序静态核对为先_prepare_training_mapping，后super()._restore_parent。没有把这些静态检查写成实际模型／Adam恢复已重跑。

[独立禁用v5计划](../../logs/c010_lmdb_mapping_integration_CPU_20261106/disabled_owned_runtime_plan_v5.json)绑定工厂／重置及v5来源，execution／training／ready／stage bridge均false，预算、输出、许可、launcher为空。旧v4、旧正式失败和已消费许可不改。

## 实际Dataset检查范围

独立探针在真实v5 IO下调用新连接层的_install_archive，验证其返回的是包裹后的真实归档BeatDataset。归档模型／训练器类随原bootstrap导入，但不构造模型：torch.load与_new_trainer被探针禁止，研究context.authorize为拒绝函数，未调用正式run_owned或任何训练grant。

原类取相同首轮顺序位置1／4095／4096／4097作为参考；候选类实际读取前4097项，未用伪造计数跳过第一次4096边界。全部10个输出字段都按dtype、shape及字节SHA比较：aud_feat、audio、emo、facial、id、pose、pose_axis_angle、pretrain_aud_feat、sem、word。

持有4096位置的实际输出张量，在4097触发真实环境关闭／重开后仍逐字段摘要不变。实际调用v5的A重置后计数为0且环境为空；B重置前**明确人工设置**旧A五轮可能留下的reads3924／cycles46，仅测试组间重置状态，不声称执行过五轮训练。B重置后计数0／cycles0／环境空，持有张量仍有效；B首次读回计数1／cycles0，与原第一样本全部字段匹配。动作与统计cache身份保持。

共4102次实际Dataset.__getitem__（原参考4、候选4097、B首项1），会真实读取训练LMDB、统计及HuBERT数组；不能写成研究载荷0。没有加载权重检查点、构造模型、前向、反向／VJP、参数更新、生成或新评分，CUDA未初始化。

## 两次旧探针STOP与观察器修正

[探针v1](../../logs/c010_dataset_mapping_boundary_20261106_v1/owner_result_v1.json)16.125秒在最后“CUDA未初始化且累计IO拒绝0”断言停止。边界和重置代码已走到末端，但没有最终字段回执，保留STOP，不按控制流补造PASS。

[诊断v2](../../logs/c010_dataset_mapping_boundary_20261106_v2/owner_result_v1.json)8.282秒在bootstrap之后停止，未再次读取Dataset。明确观察到CUDA未初始化，唯一拒绝为原NUL规则的已知拒绝，而非Dataset载荷拒绝。

v3在安装策略前仅增加只读事件／调用栈记录，确认第二次设备打开来自torch.utils.cpp_extension._find_cuda_home，经mmcv导入：`open(os.devnull,'w')`，flags33665。它被原规则拒绝后由依赖库处理；首次PyTorch版本查询的RDWR NUL打开flags130仍被允许。探针最终条件改为分阶段记账：bootstrap必须恰有这一个已知设备拒绝，Dataset期间新增拒绝必须为0。原NUL审计、全部文件／载荷权限和旧9项预期规则均未修改，没有把被拒绝动作转为授权，也不忽略其它未知拒绝。

该修改只修探针对累计计数的过宽假设；不需要再次改生产IO规则。原v1/v2源码、输出与STOP保留，不重写为通过。

## 最终实际结果与边界

[探针v3完整回执](../../logs/c010_dataset_mapping_boundary_20261106_v3/owner_result_v1.json)为PASS_ZERO_UPDATE_ACTUAL_DATASET_MAPPING_BOUNDARY：11.063秒，所属树采样RSS峰约1.595 GiB，3个记录PID/create-time身份均退出、清理无错误。四个位置×10字段全部摘要一致；持有张量、真实关闭边界、真实重置方法和B首项检查通过。累计设备拒绝1明确保留，Dataset新增拒绝0；0模型／更新／新质量分数。

原完整38468条原始记录配对的RSS9.474→1.346 GiB结果继续保留。本次实际Dataset只检查一个真实4096边界及选定位置，不冒称所有38468张量、完整五轮、模型／Adam重放或带反向的全训练内存已认证。

资源改进当前已有原始记录内容／顺序与RSS证据、实际Dataset边界／输出持有证据、组间重置及默认关闭接线。此支线收束；未来如获准新固定配对应使用v5独立许可，从原E9／Adam1510开始，不从旧140更新无检查点状态恢复。保持各755更新、总120分钟和原12 GiB门槛，技术异常仍STOP。当前不启动或排队训练，不修改默认推理、评分门或论文结论。
