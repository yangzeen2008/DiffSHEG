# R-2026-09-25-066：新 train 短链纯推理复核入口几何张力

## 目的、范围与停止历史

E-088 对 E-086 的同64个train历史几何下界做一次**不同训练索引**的小样本描述性复核，而非挑选/评估新的目标或重训。事前固定候选基址`8000/12000/28000`，每址向后最多找50个位置中的首条连续5窗，索引与E-020八条旧train链无交集；最终正好选中`8000–8004/12000–12004/28000–28004`。冻结 v5 E4、RK4/50、20已知+10提交+4前视、全后处理关闭，纯生成5窗×3链，首窗无历史，后4窗复制上一窗已提交`[10:30)`为已知前缀。只评价12个续写窗的局部SO(3)入口与三角下界；不读validation、R-016/017/052，不构造标签、优化器、模型更新或服务器任务。[v2协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/independent_train_entry_bound_v2/protocol.json)、[脚本](../../assets/probe_v5_independent_train_entry_bound.py)、[选链](../../bvh_output/root_motion_validation/principal_v5_temporalA/independent_train_entry_bound_v2/selection.json)。

首次脚本重依赖导入超过两分钟且协议目录未创建，已中止，无采样；改为直接读取已绑定的LMDB/HuBERT缓存与轻量模型导入。随后 v1 在1.4秒按旧训练源码哈希门槛**正确STOP**：checkpoint SHA相符，但生产源码已在训练后有E-058等后续改动，不能伪装源码未变。[v1 STOP](../../bvh_output/root_motion_validation/principal_v5_temporalA/independent_train_entry_bound_v1/stop.json)保留。另立v2前明确冻结当前生产源码指纹`abe758fe…`，并要求 E-083 当前运行态原输入4窗物理容差重放通过、模型state_dict哈希与E4吻合；这只为**描述性纯推理**绑定现运行态，不放行旧checkpoint接着训练。v2全部绑定通过，约38.44秒完成；模型state_dict前后不变、GT重叠和生成前缀逐值复制通过，输出张量`(5,3,34,192)`有限，缓存ID `aca2e0b8…`，与E-020索引交集0。

## 新链结果

| 指标 | 新三链（12个续写窗） | E-086旧8链（64窗，仅方向参考） |
|---|---:|---:|
| 生成历史末帧→GT首帧的手臂入口距离 RMS / P95 | `39.602° / 74.643°` | `32.363° / 63.644°` |
| GT 自身入口手臂 RMS / P95 | `2.424° / 5.063°` | `4.458° / 9.175°` |
| 若逐关节入口≤GT步长+5°，手臂首帧姿态下界>10° | `56/96` 配对，`12/12`窗有至少一处 | `279/512`配对，`64/64`窗有至少一处 |
| 按整体手臂P95+5°放宽后的全47关节×10帧姿态必要下界 | `3.578°` | `2.251°` |

新链的点位张力方向与E-086一致；不过两批都小、旧链用于构思此问题，新链也是指定训练索引而非随机代表集，**不能进行显著性推断**。逐关节条件仍比E-084实际整体P95严格；后一行都低于E-084整体姿态`10°`诊断门槛，所以依旧**不证明所有可能目标数学上无解**。新链输出已被查看，未来若提出新目标，不能把这些链称为对该目标盲法独立确认；须再预先冻结目标及门槛，选择未参与当前机制分析的train链。

原始[报告](../../bvh_output/root_motion_validation/principal_v5_temporalA/independent_train_entry_bound_v2/report.json)和[纯输出](../../bvh_output/root_motion_validation/principal_v5_temporalA/independent_train_entry_bound_v2/pure_rollout.npz)可复核。结论只加强“自生成历史—GT续写存在结构性入口差距”的描述证据，不提供平滑动作、姿态保真、表情质量或新训练收益。E-084固定回接否决、E-066/069成本/代理门槛、R-016/017/052及当前推理默认均维持。
