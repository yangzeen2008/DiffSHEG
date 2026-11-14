# C-010：真实恢复零更新验收准备完成，尚未执行

本轮把下一项收敛为一次独立、有界的真实恢复/损失接线验收，新增[准备/owner/worker入口](../../assets/c010_auxiliary_bundle_zero_acceptance_v1.py)。**只执行了prepare模式；没有启动owner或worker，没有导入真实后端、Torch、模型或训练器，没有读取权重、数据包或统计数组。** 不追加训练，不重复原12/9项或旧研究。

## 这一次验收要回答什么

未来只从同一E9/Adam1510分别恢复A/B，核对原父模型、完整Adam、参数布局和RNG；每支做一次RNG保存—扰动—恢复往返，再在相同随机流下计算原九项损失和已实现的分项选择。训练后端的run始终关闭，此验收不修改LIVE_BACKEND_ENABLED或原禁用规格。

固定为已开放val索引0、batch1、epoch10、seed730925；原train模式保留dropout和GT/noisy-GT桥，使用原forward和历史上仅计算loss的backward_G。后者名称有backward，但其函数体不执行反向。**两支合计最多2次模型根forward、2次损失图，0次backward/VJP/optimizer.step/采样/评分/检查点写入。** 读取标量和对象身份，不求导；因此不提供新的梯度证据或梯度连接完整性证明。

验收将检查：A选择结果仍是原总对象、B选择四项；相同输入/随机流的全部九项值及原总值完全一致；前向/loss后模型状态和Adam哈希不变、所有grad缓冲为空、Adam仍1510；两支实际恢复和RNG摘要一致。任何一项失败即STOP，不改容差、模式或输入重试。

输入仅为绑定的父checkpoint、原已开放100条条件/标签包及四份小型train归一化文件。包会解码后选索引0，**不声称只读取了一条压缩记录**；不读LMDB、BVH、其它权重或封存输出。原protocol中train/val四份归一化文件哈希相同已从元数据确认，实际数组与包内有效统计量的对应将在worker中核对。历史缺失HuBERT/语义字段的旧字节证书缺口不因此补齐。

## 数值限额与隔离

| 项目 | 已固定上限/条件 |
|---|---|
| owner总预算 | 180秒，执行监控在170秒停止并预留10秒清理 |
| worker预算 | 150秒 |
| owner进程树主存 | 8 GiB |
| CUDA已分配/保留峰值 | 4 / 5 GiB，worker检查 |
| 启动前可用主存/GPU显存 | 至少8 / 6 GiB，owner启动时重新读取 |
| 模型根前向/loss图 | 各最多2次，两臂各1次 |
| 更新、反向、VJP、采样、评分、checkpoint写入 | 全部0 |

本轮只读硬件快照：RTX4070 SUPER，显存12282 MiB、当时空闲10897 MiB；主存31.82 GiB、当时可用19.56 GiB。快照只支持这组准备限额，不是未来资源可用性或运行成功保证，没有初始化本轮CUDA模型。

owner独立于worker，绑定PID、创建时间、随机nonce及plan哈希；处理Windows虚拟环境启动器的祖先链。监控只计数/清理本次子进程树中匹配创建时间的进程，隐藏窗口，不触碰其它任务。STOP、超时、RSS超限或worker失败均无自动重试；真实执行目录必须全新，已有尝试不能覆盖。

worker复用新真实后端的归档安装、原父点恢复和分项loss接线，但以独立子类封住训练run/训练循环/生成/评分/保存阶段；同时拦截原trainer.update/train/save/step、Adam.step、Tensor.backward、autograd.backward/grad以及FM采样。数据文件只读白名单，写入仅限本次输出目录，网络/自动下载拒绝。上述均为已写入的隔离代码，**没有通过真实执行验收，也不冒充OS沙箱**。

退出时释放模型/Adam及实例钩子，恢复RNG、线程/确定性设置和包路径；owner处理超时强制清理。不存在自动恢复训练或从部分更新续跑。

## 本轮产物与执行边界

[固定计划](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102/plan_v1.json)、[静态准备收据](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102/static_review_v1.json)、[交接](../../logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102/final_handoff_v1.json)。入口和后端AST编译通过，原后端与旧产物绑定保持；本轮所有实际模型/loss图/反向/更新/采样/评分/真实载荷读取均0。

**下一非训练项可执行这一次已固定的零更新验收**，仅使用该独立owner；失败就保留部分记录及STOP，不自动重试或扩大范围。成功也只认证真实恢复/接线，不认证优化效果、总体目标偏移、恢复重放或联合质量；不自动进入755步/支对照、整面板生成或训练准入。当前真实运行目录尚不存在，无后台队列。
