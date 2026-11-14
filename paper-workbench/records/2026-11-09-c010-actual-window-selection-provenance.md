# C-010：实际缓存没有排除合法窗口，静止窗过滤解释不成立

2026-11-09，承接[信息范围提议收束](2026-11-09-c010-information-aperture-design-verdict.md)。本轮完成独立数据构成假说的源码与真实生产元数据核对。**当前train/val缓存的建库日志均报告排除0窗，且所有声明片段的完整34帧/stride10网格数与缓存数相等。不能把“建库过滤删除了静止窗口”当作这两个缓存的幅度失配原因。**

没有读取LMDB、HuBERT/动作/GT/权重数组，没有扫描原始BVH/WAV、重建缓存、执行原Dataset或模型/梯度/物理/Q，也没有远端操作或新预算。

## 从源码假说到实际生产证据

原冻结Dataset构造中disable_filtering=False、clean_first_seconds=clean_final_seconds=0。`MotionPreprocessor.get`只调用`check_pose_diff`，没有调用同类中的`check_static_motion`或`check_spine_angle`。`check_pose_diff`在转弧度/归一化之前，对raw Euler窗口**全部元素**计算np.std，以0.02为阈值；存下的mean_pose参照没有参与这个量。

但是，源码中有默认启用的过滤逻辑，不等于历史缓存真的删过窗口。四份已绑定motion/HuBERT manifest只声明缓存ID、样本数、表示/统计/时间轴，未保存原建库disable_filtering实参、候选数或排除原因。因此本轮进一步使用了既有真实建库日志，而没有把默认值倒写为运行事实。

排重发现，[2026-09-25既有记录](2026-09-25-v5-audio-brow-baseline.md)已按同一建库日志和时间轴重建过416片/38468窗映射。本轮复用其来源，不重新读取其回归特征、标签、模型或科学结果，也没有运行原probe。

真实建库日志为`logs/build_beat_4english_15_141_sync_v3_principal_v4.log`，649494字节，SHA-256为`68f62892ff2fc88b02ae444be627154feabb0a004be7cb2391a190d825c96db8`，与既有E102协议的input_hashes一致。当前归档Dataset成员SHA也与E102的source_hashes相等。后者是源码绑定一致，不把它扩写成建库进程当时的完整源码/环境身份认证。

train时间轴原始字节SHA同时与E102输入绑定一致；train/val时间轴均去除manifest_id后，用原排序/分隔JSON规范重算SHA，与自身manifest_id及已冻结motion manifest的引用一致。四份motion/HuBERT小清单逐字节核对当前正式spec绑定。完整[来源](../../logs/c010_window_selection_provenance_JSON_20261109_v1/source_and_metadata_bindings.json)和[源函数摘录](../../logs/c010_window_selection_provenance_JSON_20261109_v1/source_excerpts.json)保留。

## 实际日志、逐片网格与清单三方一致

对每片时间轴target_frames=F，原整秒终点E=15 floor(F/15)，长度34、步长10对应候选数：

```text
n = max(0, floor((E-34)/10)+1).
```

原日志逐片`Building cache for Pose`名称与时间轴clips顺序完全相同，逐片`clips is expected with stride 10`数与上式相等。全部468片均保留在[逐片表](../../logs/c010_window_selection_provenance_JSON_20261109_v1/all_468_clip_grid_counts.csv)，没有选片或按动作值过滤。

| 范围 | 对齐片段数 | 逐片合法网格总数 | 日志入库数 | motion/HuBERT清单数 | 日志排除窗 |
|---|---:|---:|---:|---:|---:|
| train | 416 | 38468 | 38468 | 38468 / 38468 | 0 |
| val | 52 | 4609 | 4609 | 4609 / 4609 | 0 |

train缓存ID为aca2e0b895c84e839f2f08754ceaf7d2，val为95337d7cf22c4b16b4a7c3906ad40658，分别与HuBERT来源ID一致。原日志3571..3573行和3998..4000行保存了入库数、`excluded samples: 0 (0.0%)`及Prepared完成行；[精确行摘录](../../logs/c010_window_selection_provenance_JSON_20261109_v1/build_log_summary_lines.json)归档。

据此，**H_MOTION_FILTER_REMOVED_LEGAL34_GRID_WINDOWS_IN_CURRENT_TRAIN_OR_VAL=false**，其范围是已认证对齐片段集合及该网格。原运行的disable_filtering实参没有独立记录，仍为UNKNOWN；不必猜它，零排除的实际日志及数目一致已经足够否定“有合法窗被运动过滤删除”的解释。

本轮没有反序列化数组重认证每个缓存行与原始帧的身份；逐片表的first/last cache index沿用按日志顺序累加的网格映射语义，不把它当作新的逐行数组身份验证。

## 源码中的过滤量也不等于纯运动强度

对时间t、Euler通道j的值x，方差分解为：

```text
Var_flat(x_tj) = mean_j Var_t(x_tj) + Var_j(mean_t x_tj).
```

因此，该量混合时间变化与不同通道静态姿态均值。两个通道分别恒定+1/−1度，时间变化为0，但flattened std=1，能通过0.02阈值；所有通道随时间在±0.01度变化则非静止，但std=0.01，不能通过。这只是源码过滤语义的解析反例，不是实际数据统计或动作候选。

所以**H_CALLED_FILTER_IS_PURE_TEMPORAL_VARIANCE=false**。不能看到名为check_static_motion的函数或注释中的历史排除数字，就声称它在当前get路径执行，更不能把这些注释当作这次缓存的接受/拒绝计数。本轮既不修这段过滤代码，也不重建缓存：实际零排除使它不构成已证实的当前数据删选机制。

## 没有被零排除证明的事

零排除只适用于合法窗口，不表示原始语料、所有原始帧、所有时间位置都被等权保留：

| 元数据范围 | train | val |
|---|---:|---:|
| 对齐源片尾部裁剪标记片数 | 22 | 5 |
| 对齐源片跳过数 | 0 | 0 |
| 对齐后target_frames总数 | 396330 | 47546 |
| 合法重叠窗的帧并集 | 394664 | 47338 |
| 对齐后未进入窗口并集的片尾帧 | 1666 | 208 |
| 单片最大上述片尾帧 | 20 | 15 |

这些片尾帧来自整秒截断与最后一个完整34帧/stride10窗口的边界，不是日志中运动过滤排除的窗口；没有读取动作，不能说它们更静止、更激烈或具有某种语义。22/5个对齐裁剪标记也不等于这些片尾计数，二者所处阶段不同。

另外，重叠窗口和20已知/14自由的训练mask会造成逐帧曝光差异。v19已经给出配置期望的样本内位置系数，未据此推断实际recording帧的抽样/梯度权重。本轮尚未将这些量合成逐录制帧分布。

## 研究决定及唯一下一步

“删除静止窗造成当前幅度失配”这条具体提议收束；不启动过滤开关、清缓存、重新建库或数据补采。零排除并不否定所有数据分布问题，也不证明模型欠训练、目标偏置或采样网格已是主因。

下一步只做一次**窗口网格与已知/自由mask的录制帧曝光映射及可否证性判别**：复用这468片元数据与原训练归约/采样合同，计算每帧被多少个窗口覆盖、分别落在哪些局部位置和已知/自由角色；把确定性计数、配置期望与真实训练随机模式/批归约严格分开。检查stride10是否产生可区分的相位/边界曝光模式，以及这种模式能否提出区别于位置编码、真实动作时序和推理提交边界的可证伪预测。若不能，明确仅为采样几何，不据此改权重或读更多数组。

该工作仍限源码、现有元数据与标量/整数运算；不运行模型、不读动作/GT/HuBERT数组、不启动物理/Q、远端或新训练预算。不延长已拒绝的长窗/信息范围接口链。

主要根因仍未唯一识别。原正式I/AT完整九项负结果、当前六比较REGRESSION_STOP、17340成本/30核心、H_P_DEFICIT_ONLY=false及全部收益/退化保持；自然度NOT_MEASURED、协调NOT_ESTABLISHED、独立确认/人群泛化未建立。原neural最终RNG/flags UNKNOWN、IO11细节UNKNOWN、首observer身份UNKNOWN及32MiB运行期限制不回填。

## 交付

[独立标准库分析源](../../assets/analyze_c010_window_selection_provenance_v1.py)只执行一次，原生退出0；[result](../../logs/c010_window_selection_provenance_JSON_20261109_v1/result.json)、全部逐片数、日志摘录、来源/源码及manifest归档。没有远端或研究worker，旧STOP/claim/源码/未知与预算保持；不重跑旧E102或本轮分析。
