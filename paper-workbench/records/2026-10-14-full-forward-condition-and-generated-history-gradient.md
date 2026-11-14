# 完整前向条件与生成历史物理梯度验证

R-2026-10-14-032 / E-300 / D-250 / C-048，2026-10-14。**完整参考图在三方向、两固定尺度下通过6/6物理导数核对；仅恢复当前条件的参考通过2/6。三实际模型普通前向和两检查点前向的完整窗口/前缀/掩码/提交值一致，物理监测梯度契约在此单例完成验证。** 实际5600次joint/audio/expression/gesture调用、两个全156042224坐标参数VJP；没有优化器或参数更新，原训练/推理源码保持。这里解决物理监测函数的一阶导数契约，尚无新质量改善或训练准入。

## 两条真实依赖路径

对照以同E9、实际B1、Scott片段、seed144123、cold四窗60提交帧、RK4/50及隔离Double执行。原模型保持。当前条件参考只移除原transformer.py第799行FM-x0条件detach；完整参考还移除第806行已知前缀表情条件detach。完整实际UniDiffuser源码的可执行AST只在这些节点不同，模型552参数名称、形状、偏移和原源权重相同；DDPM/velocity和原训练策略不变。

后续窗口名为gt的张量实际来自前面窗口的生成结果，cold前缀requires_grad实测[False,True,True,True]。因此把它当固定外部GT会漏掉历史条件依赖。E299仅移除当前条件的参考是单路径参考，其“完整条件”称谓应以本次双路径定义限定；旧文件和旧结果不覆盖。本轮两张地图都由实际网络执行，未替换模拟回调。

## 全值前向及完整参数导数

保存67个数组，包含三个普通前向和两个检查点前向各13个完整提交/窗口/前缀/掩码数组，以及两个输出cotangent。五条前向中65数组逐值核对通过，原60提交帧与E296归档完全相同。两参考图的输出层物理能量和cotangent与原输出层完全保持；独立CPU/SciPy能量一致。两完整VJP各1.248GB、552参数/156042224坐标，全部有限性、未连接参数零值、命名digest和分支范数重新从文件复核；共312084448坐标，三条归档单位方向也全量核验。

| 原完整参数单位方向 | 原停止梯度图配对 | 恢复当前条件 | 再恢复生成历史条件 | h/2真实微扰导数 |
|---|---:|---:|---:|---:|
| joint_Adam | 0.03600336759 | 0.03428191023 | 0.03413107255 | 0.03413107259 |
| B1_activity | 3.991676851 | 3.991852184 | 3.991860761 | 3.991850302 |
| B1_centered | 0.7958712368 | 0.8324300102 | 0.8369359571 | 0.8369365563 |

门沿用E299预定abs1e-7+rel1e-4×|完整梯度配对|，h=1e-4、h/2=5e-5均使用旧实际微扰结果，未新挑尺度或放宽容差。完整参考6/6通过、单路径2/6；两分辨率全部12个参考配对在[作者复核](../../logs/e300_physical_reference_20261014/author_review_r2.json)保留。通过含义是这三既有方向下的一阶导数匹配；有限中心差分不能证明所有参数方向或所有片段精确等价。

![同值前向与不同反向契约](../../logs/e300_physical_reference_20261014/physical_reference_validation_v1.png)

## 对论文和后续方法的影响

原图停止梯度是训练计算图政策，而物理活动保护需要监测函数在参数改变时的真实前向导数。恢复当前条件及生成历史条件，前向保持而导数校准改善，给出本单例的路径隔离证据；不将原训练policy宣布为生产错误，也不把参考图自动迁入训练。此前原反向梯度内部等价仍成立，不能代替物理微扰契约。

对本例物理能量，若以完整参考a定义一阶项，可把ΔP−aᵀv作为相对此导数的余项解释；先前用aₛ所得剩余还含一阶错配。没有测整段Hessian上界，不按旧剩余拟合步长或权重。E296/E298真实有限点越界及旧候选STOP保持；E299四个质量导数尺度配对仍未通过，有限矩阵余量0仍不外推全空间。原CFM和辅助loss反向图也尚未被验证为重新运行loss的全前向导数。

下一应在冻结契约下明确完整多组活动保护与实际有限质量准入的机制；这轮不生成位移、不启动新学习。当前只一片段/一seed/右手指full单位，不能作为独立泛化、动作质量提升或方法创新定案。论文增补单独保存为[完整梯度验证稿](../../article/full_forward_gradient_validation_2026-10-14.md)，三冻结论文及旧两篇讨论保持。

## 真实成本与资源终态

GPU父474.640秒，HostRSS峰4.327GiB、CUDA allocated峰2.616GiB；20分钟owner/18分钟worker、Host8GiB/CUDA6GiB、5600调用及4GiB梯度导出预算内。三个阶段源参数/8buffers/模式/RNG恢复，grad为空；实际exit0、errors空、Job为空且Job/Popen handle关闭，CPU用出生时间/PID再次确认原worker停止。首次CPU审查误把原Float32全零空前缀当Float64，保留失败及原审查/计划；r2仅修正首窗前缀类型并明确零值，完整parity/梯度门保持，GPU不重跑。生成前缀/实际输出Float64保持。两个真实参数VJP，优化器/模型更新0，累计实际学习仍6；不读取sealed、不改默认推理/精度。CPU复核为同作者，非独立研究者。

证据：[源码AST审查](../../logs/e300_reference_source_prepared_20261014/source_review_v1.json)、[实际协议](../../logs/e300_physical_reference_20261014/protocol_v1.json)、[准备审查](../../logs/e300_physical_reference_20261014/prepared_CPU_review_v1.json)、[原CPU冻结计划](../../logs/e300_physical_reference_20261014/CPU_review_plan_v1.json)、[原CPU失败](../../logs/e300_physical_reference_20261014/CPU_review_failure_v1.json)、[最小r2修正计划](../../logs/e300_physical_reference_20261014/CPU_review_plan_r2.json)、[原生终态](../../logs/e300_physical_reference_20261014/actual_outcome_v1.json)、[实际worker](../../logs/e300_physical_reference_20261014/worker_result_v1.json)、[67实际数组](../../logs/e300_physical_reference_20261014/raw_forward_and_physical_cotangents_v1.npz)、[全地图复核](../../logs/e300_physical_reference_20261014/author_review_r2.json)、[执行器](../../assets/probe_e300_physical_reference_v1.py)、[CPU审查实现](../../assets/audit_e300_physical_reference_r2.py)。
