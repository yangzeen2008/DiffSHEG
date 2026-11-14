# R-2026-09-26-006：眉毛系数越界的目标来源与时间位置

关联 **E-124**，追查[E-123入口接续离线筛查](2026-09-26-v5-brow-entry-hermite-screen.md)的范围门槛。首版分析在逐通道数组的形状断言处停止，未产出范围结论；保留[首版协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_range_provenance_v1/protocol.json)与[失败回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_range_provenance_v1/failure.json)，仅修正该断言后另行冻结v2。两版均未调用模型、训练或读取封存验证输出。

复用E-114原12条和E-120另选四条训练片段的原模型16窗滚动数组，按每片180个唯一帧还原物理眉毛五系数。档案中的面部均值/标准差与训练缓存`json_mean/std.npy`前五项**逐值一致**；独立核验重新拼接重叠窗口、还原单位，并复算合并、逐片与逐通道共3258个数值字段。计数单位是“通道×帧”，不把重叠窗口或相邻帧视作独立样本。范围采用`[0,1]±1e-6`，避免浮点还原在零附近的约`1e-9`误差冒充越界。

| 来源和提交区 | 越界值/总值 | 比例 | 方向 | 最负值 | 越界幅度中位数 / P95 |
|---|---:|---:|---|---:|---:|
| 旧12片 GT | 0/9000 | 0% | 无 | 约−5.9e−9（容差内） | — |
| 旧12片原生成 | **1234/9000** | **13.71%** | 全部略低于0，无>1 | −0.01764 | 0.000764 / 0.00523 |
| 另选四片 GT | 0/3000 | 0% | 无 | 约−5.9e−9（容差内） | — |
| 另选四片原生成 | **410/3000** | **13.67%** | 全部略低于0，无>1 | −0.00830 | 0.000739 / 0.00425 |

越界主要在靠近零的压眉通道：旧片`browDownLeft/Right`分别568/468个，占该队列全部越界的约84%；新片154/160个，约77%。眉心上抬在两批均为0。旧片入口三帧越界率12.85%，其余七帧14.08%；新片为12.11%与14.33%。冻结的“入口率至少为内部两倍”描述判据两批都失败。首窗也已有负值（旧207/1800，新54/600），因此它**不是只在滚动接缝发生**的现象。

对应运行身份的[`models/flow_matching.py`](../../models/flow_matching.py)、[`datasets/beat.py`](../../datasets/beat.py)、[`trainers/ddpm_beat_trainer.py`](../../trainers/ddpm_beat_trainer.py)当前SHA与E-114归档一致。当前路径对面部目标按均值/标准差归一化，FM采样以速度积分形成自由值，写出时作逆归一化；上述路径没有对眉毛输出施加`[0,1]`投影。训练缓存目标在本批片段内有界，而自由生成并非严格有界，与实测结果相符。这是**本批模型输出支持集的轻微失配**，不是数据目标本身越界，也不能据此断言Flow Matching数学原理错误。

E-123要求“不新增越界”的范围门槛在这些GT上有数据依据；但原模型多数负值幅度很小，**越界计数不能与视觉严重程度画等号**。E-123仍因逐片幅度门槛明显失败，不能因越界程度较小而翻案。这里没有测试裁剪：将负数硬截为零可能形成平台、改变幅度或把导数误差移到边缘。范围问题并不集中在窗口入口，因而也不能用它单独解释E-122的入口高频。下一轮若考虑边界约束，应另立候选并联合检查保真、动态幅度、入口/内部导数与闭环历史，当前不改默认输出或启动长训。

- [v2冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_range_provenance_v2/protocol.json) / [逐片逐通道结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_range_provenance_v2/summary.json)
- [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_range_provenance_v2/verification.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_range_provenance_v2/completion.json)
- [v2分析](../../assets/audit_v5_brow_range_provenance_v2.py) / [核验源码](../../assets/verify_v5_brow_range_provenance.py)
