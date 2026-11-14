# C-010：独立 v5 新学习路径零更新验收通过

2026-11-07，持续循环执行已准备的独立 v5 单次验收。**I、AT 两组均完整通过，55.062 秒，总 4 次根前向／4 次整网 VJP／0 更新。** 两组从同一原 E9／Adam1510 独立冷恢复，前组登记进程退出后才启动后组；没有额外模型观察或旧测试重跑。

## 本次实际通过的范围

| 核对项目 | I | AT |
|---|---:|---:|
| 原生完成微批 | 1 | 1 |
| 根前向／VJP 尝试／VJP 完成 | 2／2／2 | 2／2／2 |
| clip／step 尝试／step 完成 | 0／0／0 | 0／0／0 |
| 原优化器恢复构造／grad API／save API | 1／2／1 | 1／2／1 |
| 模型与 Adam 不变、缓冲与 RNG 恢复 | 通过 | 通过 |
| E9 诊断快照保存／重新装载验证 | 1 | 1 |
| 登记身份退出 | 3／3 | 3／3 |

原始九项 loss 的完整性、所有九项 adjoint、552 个参数／156,042,224 坐标的有限整网梯度检查均由实际 runtime 路径执行。两组恢复锚点逐项完全一致，包括 model、Adam moments、step1510、layout、初始 RNG、原数据顺序与三条共享日程声明；worker PID／创建身份不同。I 与 AT 的第二端点按原独立／对偶规则分别执行，没有沿 I 的终点恢复 AT。

Owner 总状态为 `PASS_NEW_LEARNING_PATH_ZERO_UPDATE_ACCEPTANCE`，两组监督均为 `PASS_STAGE_HANDOFF_ONLY`，worker 均为 `COMPLETE_ZERO_UPDATE_LEARNING_PATH_ACCEPTANCE_ONLY`。本轮回读再次按 PID＋创建时间确认全部 6 个登记身份退出，清理错误为空。原生计数直接保留，不再使用此前停点派生的零计数。

两个诊断文件各 1,878,133,730 字节，总 3,756,267,460 字节。worker 已分别执行 `torch.load(..., mmap=True)` 并核对 model／Adam 哈希；本轮在 worker 退出后又流式重读两个文件的全部字节，大小和 SHA-256 均匹配原发布回执。两文件含各自 arm 元数据，文件 SHA 不要求相同；这不是训练端点或发布权重。旧文件不删改。

实测最大全进程树 RSS 为 5,425,205,248 字节。周期遥测中最大 CUDA allocated 为 7,662,106,112 字节、reserved 为 8,462,008,320 字节；这些是采样观察值，不是完整 allocator 峰值仪表。原 16 GiB RSS／10 GiB allocated／11 GiB reserved、1200 秒总限／420 秒每组／60 秒遥测门均未改变。两组 IO 拒绝计数各 405 保留，不把缺少逐项原因的计数解释为泄漏或失败。

48 份运行来源绑定保持。V1–V4 原 STOP、native null 或 root hook 计数、claim、激活身份全部保持；v5 PASS 不改写先前失败。原创建身份开销、字节路径、混合换行和 cuBLAS 进程配置修复已在本次真实通路一并通过，不再为这些旧故障追加接口套件。

## 它没有证明什么

本次没有调用真实 clip 或 Adam.step，没有跨两个微批完成原累积更新，也没有保存／恢复已更新的干净端点；没有执行完整 epoch、风险测量、动作生成或质量评分。因此它验证了新学习路径的**双分支求导、状态恢复与零更新序列化**，没有认证完整训练、动作改善、训练充分性、目标匹配或方差是唯一抖动来源。

此前两固定录制的对偶梯度／Adam 公式方差结果和全部旧质量收益／退化保持，不追加噪声或来源复核。接下来有科学判别力的问题仍是已有 [等计算成本 I／AT 学习设计](2026-11-07-c010-antithetic-equal-compute-learning-design.md) 中的学习→质量传递，不重新设计评分或重开 C7／直接尺度补偿。

## 下一步：最小真实更新准入，不重复零更新

按用户最新澄清，训练可以依证据有条件追加。当前尚未验证的必要技术环节是原 clip、Adam 更新、两个微批累积、更新后的计数／状态与干净保存。

下一只准备**独立训练角色和最小更新准入方案**：拟 I／AT 各从原 E9／Adam1510 恢复，原 epoch10 顺序的前两个 batch128 微批各执行双分支，完成原累积边界的一次 clip0.5／Adam 更新；总提案 8 根前向／8 整网 VJP／2 更新。完整九项、原 FP32、LR2e−5、随机日程和第一分支缓冲提交保持，不能复用零更新角色。该方案用于验收新更新通路，不是质量对比实验，不据 1 步结果推断 AT 科学有效。

目前只有后续范围提案，尚须固定时间／资源／快照／失败清理合同并落实必要训练准入；本轮没有创建训练角色、启动任何更新、生成或评分。已有各 755 步／共 1510 更新及完整评价的大对照仍未准入，不能从这次零更新 PASS 自动扩展到完整运行。后续有界短训依据用户现有条件授权推进；正式长训或显著增加资源仍需明确启动授权。

证据：[原 owner PASS](../../logs/c010_antithetic_zero_update_real_20261107_once_v5/owner_result.json) · [I 原生回执](../../logs/c010_antithetic_zero_update_real_20261107_once_v5/PROBE_I/completion.json) · [AT 原生回执](../../logs/c010_antithetic_zero_update_real_20261107_once_v5/PROBE_AT/completion.json) · [磁盘重哈希与六身份退出回读](../../logs/c010_antithetic_probe_acceptance_readback_CPU_20261107_v1/acceptance_readback_v1.json) · [下一步提案，未激活](../../logs/c010_antithetic_probe_acceptance_readback_CPU_20261107_v1/next_step_v1.json) · [不变来源和历史 STOP](../../logs/c010_antithetic_probe_acceptance_readback_CPU_20261107_v1/preserved_bindings_v1.json)
