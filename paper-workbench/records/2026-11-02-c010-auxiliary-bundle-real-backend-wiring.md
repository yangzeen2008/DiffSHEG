# C-010：真实后端接线已实现，入口关闭，未运行

本轮完成当前入口指定的真实后端代码接线：[独立后端](../../utils/c010_auxiliary_bundle_real_backend_v1.py)。复用E095归档的原模型、训练器、数据集和RK4采样器，连接既有CPU指标生产器；加入停止、清理及干净检查点/RNG旁件钩子。**仅实现并静态编译；模块没有被导入、实例化或调用，没有真实恢复、训练、生成或评分证据。**

## 关闭状态与原代码来源

模块顶层只引入标准库和原准备组件，不引入数值库、模型、训练器或数据集，无CLI和自动启动。唯一公共run的第一条语句是准入检查，第一道条件是字面量LIVE_BACKEND_ENABLED=False；没有环境变量或命令行开关。准备规格同时保持training_authorized=False、owner_budget=None、output=None，不能执行。没有签发owner、创建运行命令或后台队列。

原训练器与当前仓库版本已有差异，因此不能静默使用今天的训练器代替E095。未来工作进程的代码路径会从已绑定source_snapshot.zip提取、逐文件匹配原protocol的source_hashes，并路由到独立归档目录；已有当前C010准备组件仅作调度/装配辅助，后续生产utils叶模块来自归档。要求新鲜模型/训练器/数据集命名空间，不调用旧run_v5_late_lr_pair的prepare/run，也不继承其历史训练授权或封存输出读取。

[静态审阅工具](../../assets/review_c010_auxiliary_bundle_real_backend_v1.py)只读代码、JSON及源码ZIP，核对原forward、backward_G、update、clip_norm、save及sample_with_inpaint的方法来源和签名，并编译新AST，不执行其函数体。已保存[审阅收据](../../logs/c010_auxiliary_bundle_real_backend_CPU_20261102/static_review_v1.json)和[源码绑定](../../logs/c010_auxiliary_bundle_real_backend_CPU_20261102/source_bindings_v1.json)。初次内联审阅脚本误将注释当作AST语句位置，在创建产物前停止；只修正审阅器的body[1]为body[0]后完成，无后端尝试或真实动作重试。

## 已写入的真实阶段

1. **同父点恢复与损失选择。** 原全参数模型独立从E9/Adam1510恢复；核对原模型、完整Adam、moments、参数顺序与FP32范围，仅改两支共同LR为2e−5。A/B恢复模型、原Adam、参数布局及完整Python/NumPy/Torch/活动CUDA RNG摘要的比较，位于B第一次更新前。RNG摘要显式编码NumPy全部状态字节，不能复用会对NumPy数组截断repr的模型状态序列化器。
2. **保留原训练桥与更新生命周期。** 原forward继续生成GT/noisy-GT前缀，原backward_G计算并记录全部九项。仅在当前实例上包裹该loss方法，A返回原总对象，B选择四项；原update继续负责除数、backward、0.5裁剪、Adam.step及zero_grad。检查点配置记录分支和实际反向项，避免把B产物误认成九项训练。没有改仓库原训练器、模型或默认入口。
3. **固定配对数据/随机流。** 代码按原全train38468、五轮、128×2累积、68尾批及原sample_mean_v1规则，使用相同的原epoch顺序和逐微批种子。直接调用归档BeatDataset并以零worker逐批collate，禁建缓存，不保留多进程prefetch生命周期；此调度尚未实测，不声称已证明与历史worker实现逐字节一致。梯度诊断必须为0，不自动增加smoke或额外梯度查询。
4. **实际采样接线。** 三模型分别调用原sample_with_inpaint，RK4/50、34帧、各自10:30历史、60帧唯一提交，不加新平滑或168维冻结。噪声观察钩子仅记录原randn/randn_like返回值，不替换噪声内容或求解器；按实际根forward计数，训练和生成分别记录。全部30条生成回执和文件摘要成立后才进入评分准备。
5. **生成后标签及原评分器。** 五源骨架注册表全部核对后，才经原DeferredScoringLabels读取标签和装配60帧；提交数组再次与回执匹配。随后把30份独立输入交给原c010_arm_screen_metrics.py的CPU新解释器，因为原生产器拒绝模型/训练器同进程。Windows子进程隐藏窗口，失败不重试。仅产出原物理指标，仍为METRICS_COMPLETE_NOT_JOINT_QUALITY_ADMISSION；**全参数对照的联合决策层尚未接好**，不误用旧小头/168维保护门。

规格中的755更新/支、1505训练forward/支、24000生成field及30评分记录都是**代码预定量，不是本轮观测**。实际调用全部为0。

## 停止、干净恢复点与清理钩子

- 总时限、分阶段时限、STOP_REQUESTED、合并工作进程/评分子进程RSS及CUDA峰值检查接入各阶段和实际forward；这些钩子未实测，也不是独立owner watchdog的替代。数值预算未填写，不能把历史耗时作为硬上限。
- 在每个微批更新前后落盘尝试/完成事件。若优化器步进中断，标记partial_optimizer_step_possible，不把不确定的活状态当成干净恢复点。STOP不重试、不缩批或增加预算。
- 每个epoch仅在完整累积、step及zero_grad之后保存原trainer检查点，并保存RNG/游标/分支/父点/规格摘要旁件；按支保留恢复点，B开始时不把A检查点当成B的最近恢复点。只保存可供审查的恢复材料，**没有自动续训器、手动resume签发器或已验证的恢复重放**。
- finally负责终止/等待评分子进程、移除loss实例闭包和模型计数钩子、释放模型/Adam引用及LMDB句柄，恢复进入时的RNG、确定性/线程设置和包路径。闭包在释放模型前移除，防止绑定方法循环引用额外保留模型。所有生命周期均为代码实现，未被本轮执行认证。

## 实际边界与下一项

本轮只读源码与JSON元数据，权重、generation_features、loss_labels的路径/大小/SHA从既有收据复制，**没有打开这些文件**。审阅进程的文件审计拒绝NPY/NPZ/TAR/BVH/LMDB等载荷；没有导入Torch/NumPy/研究模块。0模型、VJP、更新、采样、评分和真实载荷读取；新增合成测试0，旧12项和9项均未重跑。原组件、上一轮适配器、来源注册表、旧分数/失败/冻结写作稿均保留。

[关闭规格](../../logs/c010_auxiliary_bundle_real_backend_CPU_20261102/disabled_wiring_spec_v1.json)、[最终交接](../../logs/c010_auxiliary_bundle_real_backend_CPU_20261102/final_handoff_v1.json)。

下一非训练推进只准备一次**独立有界的真实恢复零更新验收**，针对本新后端的父模型/Adam/RNG恢复与分项loss接线，必须隔离原update/step、训练run、全val采样和评分。现有真实训练入口继续关闭；没有owner与数值限额就不执行。不得以本次静态通过代替真实恢复认证，也不再扩展替身面板、重跑旧研究或旧接口套件。后续真实训练及联合质量验收仍未准入。
