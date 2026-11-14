# 独立评估入口的只读修复

记录：R-2026-10-10-001；实验：E-159；决策：D-106。状态：**READ_ONLY_EVAL_IMPLEMENTED_TESTED**。`--mode eval`现在直接加载指定检查点，执行一次既有验证评分，不更新模型、不覆盖检查点、不隐式准备数据缓存。当前独立入口支持BEAT单进程。

## 问题与实现

旧入口先复制指定权重到`latest.tar`，再把验证集同时作为训练集传给`train()`；设置`debug=True`只停止每轮的批次循环，外层最多99999轮。评分前会执行反向与Adam更新，不能用作只读评估。该问题由源码确认，本轮没有执行旧入口，也没有据此推翻使用独立冻结脚本得到的历史实验结果。

[runner](../../runner.py)改为调用[trainer.evaluate](../../trainers/ddpm_beat_trainer.py)。指定`ckpt`直接传给`load(..., restore_optimizer=False)`，保留统计、面部身份、FM条件、配置与模型key检查；不依赖检查点中的Adam状态，不创建optimizer，不调用训练、保存或选模，不强制改变debug/epoch/resume设置，也不记录wandb训练事件。

训练内验证与独立评估共用抽出的`_evaluate_loader`。逐批评分保持原语义：GT前缀只评分实际提交区，可另做无历史首窗；PCK/MSE、SRGR、batch内Diversity及整batch样本上限不改。默认遍历完整验证集，显式debug仍只评分第一批。返回的协议说明该评分属于独立窗/真实历史条件诊断，`quality_admission=NOT_EVALUATED`；它不代替多窗自身历史的联合质量准入。

[状态隔离](../../utils/evaluation_runtime.py)在正常和异常退出时恢复encoder与评估器各子模块的混合training状态和buffers；不清除既有梯度，不复制未变buffer以免增加其autograd版本。已有随机流隔离覆盖DataLoader迭代和采样。参数在加载指定检查点后只读。

独立审查另发现Dataset默认可能创建缺失缓存。eval现在显式`build_cache=False`，缺`data.mdb`直接失败，以`readonly=True, lock=False, create=False`打开已有LMDB，并跳过model/meta目录创建。缓存须单独通过`prepare_cache`准备。其他数据模式继续保留既有构建职责。

独立分布式eval当前明确拒绝：旧训练验证的drop尾和rank内FGD归约保留历史行为，不在本次修复中悄悄改成新的统计口径。TalkSHOW的独立eval也在模型构造前明确拒绝，避免回落到训练循环。

## 有界验证

- 首轮评估/训练逻辑/训练安全/累积尾批四模块39项通过，0.954秒；[观察回执](../../logs/progress_20261010/eval_targeted_receipt.json)是终端摘要，非完整原始日志。
- 缓存修补后的评估/音频/部署契约/custom/Windows loader五模块47项通过，11.630秒；[观察回执](../../logs/progress_20261010/eval_cache_related_receipt.json)同样明确其证据类型。
- 最终9项评估回归通过，[完整原始日志](../../logs/progress_20261010/eval_final_checks.log)。包含默认三批完整遍历、显式debug和样本上限、指定权重实际加载、检查点目录逐文件字节不变、无Adam/训练/保存/wandb调用、既有梯度保留、前缀提交切片、首窗附加评分、成功和异常RNG/BN恢复、未变buffer版本保持及缺缓存负控。
- Python语法检查通过。独立审查确认抽出的逐批循环与本轮起点AST一致，并复核了缓存只读修补。

全仓CPU回归在600秒停止预算内通过，父进程墙钟415.09秒；终态与范围记录在[回执](../../logs/progress_20261010/regression_all_receipt.json)及[完整日志](../../logs/progress_20261010/regression_all.log)。全仓开始后增加了缓存拒绝与最终权重加载负控，因此最终评估模块另复跑；新梯度组合模块由E-160单独验证。全仓计数以日志为准，不把启动时版本的全仓通过代替后续增量代码验证。

## 版本与使用边界

[本轮补丁](../../logs/progress_20261010/eval_changes.patch)以已有未提交工作树为起点，只包含本轮修改。runner和trainer起点在修改前复制；Dataset起点由反向去除两处已知补丁重建，记录这一较弱的来源，不称修改前逐字节快照。

本轮没有研究模型前向、真实验证集评分、采样、权重更新、服务器运行或封存候选输出读取。现有研究检查点保持原样。修复改变了当前runner/trainer/Dataset源码身份；E154–158历史归档保留，新协议必须重新绑定当前依赖，不能拿旧冻结哈希启动新任务。

需要真实评分时沿用已核验配置并显式指定`--mode eval --ckpt <checkpoint>`。先确认缓存和统计身份，按既有`--no_fgd`等协议运行；该命令不会自动产生联合质量PASS或晋升权重。本次没有启动该真实评分。
