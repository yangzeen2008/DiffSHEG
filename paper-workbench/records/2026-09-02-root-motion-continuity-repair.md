# R-2026-09-02-002：长序列动作连续性的根修复

## 结论

此前的 25°/帧限速和局部 SO(3) 曲率抑制只能作为安全层，不能证明模型本身已学会
自然连续动作。本轮将正式方向改为“训练时显式学习 24 帧已知前缀到 10 帧未来”的
条件生成，并对交界处、手臂链和稀疏尖峰直接施加训练约束。五轮准入实验已在关闭
所有限速、平滑与 release blend 的条件下完成训练与 checkpoint 审计；但纯模型长序列
输出尚待视觉验证，因此仍不允许启动 500 epochs。

## 已定位的根因

1. 旧 FM 训练只把动作、音频和时间送入网络。长序列推理虽然在 ODE 每一步钳住已知
   前缀，但网络没有显式的“这是已知上下文”掩码，也没有独立的干净前缀条件。
2. 主向量场和 x0 重建损失平均覆盖整个 34 帧窗口；而长序列真正需要新生成的是最后
   10 帧，训练预算被前 24 帧稀释。
3. 速度、加速度和 jerk 原先对 47 个关节、全部时间位置取均值，少数小臂的大幅旋转
   会被躯干、手指和正常帧淹没。
4. 固定 7 帧 release 只处理 10 个自由帧中的前 7 帧，后三帧仍可能把局部异常带入
   下一窗口。把 release 扩为 10 帧可作结构诊断，但仍会改写生成轨迹，不作为根治结论。

需要特别澄清：FM 的训练路径 `x_t=(1-t)x_0+t x_1` 与推理时已知前缀采用的噪声路径
在边缘分布上是一致的；问题不是“漏造一种前缀噪声”，而是模型没有显式识别已知区、
损失也没有聚焦实际的未来区和边界。

## 模型和训练修改

- [模型](../../models/transformer.py)：为表情、手势两个分支分别加入干净前缀与布尔掩码
  的条件嵌入；联合模型按 141/51 维正确拆分条件。
- [FM 采样](../../models/flow_matching.py)：启用前缀条件的 checkpoint 在每个 ODE 步都接收
  与训练相同的 `gt + outpainting_mask` 契约。
- [训练器](../../trainers/ddpm_beat_trainer.py)：主向量场与 x0 重建可只监督后 10 帧；
  SO(3) 速度/加速度/jerk 对肩—上臂—小臂—手腕链加权，交界及未来区额外加权，并增加
  最坏 10% 手臂角速度误差的 tail loss。
- [前缀契约](../../utils/prefix_conditioning.py)：空字典和首窗口统一转成显式“全未知”条件；
  训练按样本混合 80% 有前缀与 20% 无前缀窗口，并给已知上下文加入 0.02 标准差扰动，
  避免模型只会 teacher-forced 后续窗口。已知帧在 temporal loss 前硬锚回 target，不能再
  通过移动第 24 帧来虚假降低边界损失。
- 速度、加速度和 jerk 的交界权重现在按导数阶数分别对齐同一个 24→25 帧边界；旧实现
  的二、三阶索引分别晚 1、2 个位置，虽常被 radius 覆盖，但不是精确同口径监督。
- [关节布局](../../datasets/beat_bvh_layout.py)：权重通过 sync-v1 或 canonical sync-v2 的
  关节名映射，不硬编码 141 维通道号。
- [启动器](../../assets/server_root_motion_pilot.py)：仅提供单批次 smoke 和 5 epochs pilot，
  不包含 500 epochs 入口；启动前校验 canonical layout、时间轴、归一化统计、缓存绑定
  和远端代码哈希。
- [专用验证器](../../assets/server_root_motion_validation.py)：固定 sync-v2、最终编号
  checkpoint、blend=0、限速=0、平滑=0，分开运行预测前缀顺序推理和无前缀首窗口推理，
  不再复用硬编码 sync-v1 的旧验证参数。

## 二次代码审查发现并已修复的阻断项

1. 训练循环在 `overlap_len=0` 时传入空字典；前缀模型原先把它当成有效条件并直接读取
   `gt/mask`，正式 pilot 会在第一批崩溃。现已统一为空的全未知条件，并用真实 Trainer
   完成一次前向、反向与有限梯度检查。
2. 原 temporal loss 直接使用模型预测的全部 34 帧，允许模型改动本应钳住的前 24 帧；
   现与推理一致，先硬锚已知区域，再只对终点落在自由区的导数监督。
3. 只训练有前缀窗口会导致长序列第一窗分布外。现采用 20% 无前缀样本，验证同时报告
   10 帧 teacher-forced future 指标和最多 64 个完整首窗口指标。各样本先按自己的有效
   帧归一化再做 batch 平均，避免 34 帧首窗口因监督帧更多而把名义 20% 放大到约 46%。
4. canonical 预处理不再接受来源不明的预选 141 通道 BVH，只允许从原始 228 通道按
   canonical 索引提取，防止旧 sync-v1 数据被重新贴标签。
5. 前缀长度、步长、无条件比例、上下文噪声、FGD 组合等参数加入失败前置检查；
   `prefix_frames` 必须等于 `n_poses-stride`，错配会在训练前直接终止。

## 五轮准入配置

| 项目 | 值 |
|---|---:|
| experiment | `beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1` |
| cache | `beat_4english_15_141_sync_v2`（canonical 141） |
| known / future | 24 / 10 frames |
| vector field + x0 | 仅后 10 帧 |
| conditional / first-window mix | 80% / 20% |
| prefix context noise | 0.02（normalized units） |
| Vel / Acc / Jerk | 100 / 50 / 10 |
| arm / forearm weight | 4 / 6 |
| future / boundary weight | 2 / 4（radius=2） |
| worst-tail loss | 25，最坏 10% 手臂角速度误差 |
| sampler | RK4，50 steps |
| artificial release blend | 0 |
| angular speed cap | 0（关闭） |
| local smoothing | 0（关闭） |
| epochs / batch / seed | 5 / 256 / 1234 |

## 当前有界证据

为了隔离旧 7 帧 release 的结构缺口，先在两个已确认异常片段上做了 10 帧完整释放回放。
这不是新模型推理结果，也不是最终方案，只说明“三帧未覆盖”确实贡献了边界尖峰。

| 窗口 | 指标 | 旧 blend7 | 完整 10 帧结构回放 |
|---:|---|---:|---:|
| 1392 | 手臂最大角速度（°/帧） | 63.7685 | 16.8009 |
| 1392 | jerk P99 | 17.8448 | 14.3175 |
| 1392 | rotation MSE | 0.123985 | 0.122267 |
| 1392 | PCK@0.5rad | 0.850621 | 0.855053 |
| 1447 | 手臂速度 P99（°/帧） | 15.8973 | 11.6615 |
| 1447 | jerk P99 | 20.7824 | 16.5216 |
| 1447 | rotation MSE | 0.094666 | 0.093652 |
| 1447 | PCK@0.5rad | 0.909279 | 0.909870 |

原始报告：
[窗口 1392](../../bvh_output/final_boundary_review/window_01392/root_release_report.json)、
[窗口 1447](../../bvh_output/final_boundary_review/window_01447/root_release_report.json)。

可视材料：
[1392 正常速度](../../bvh_output/final_boundary_review/window_01392/root_gt_raw_fullfree_fullspeed.mp4)、
[1392 边界慢放](../../bvh_output/final_boundary_review/window_01392/root_gt_raw_fullfree_boundary_slow4x.mp4)、
[1447 正常速度](../../bvh_output/final_boundary_review/window_01447/root_gt_raw_fullfree_fullspeed.mp4)、
[1447 边界慢放](../../bvh_output/final_boundary_review/window_01447/root_gt_raw_fullfree_boundary_slow4x.mp4)。

## 2026-09-02 服务器准入结果

数据盘同步后发现并拦截了一次错误缓存来源：旧 `sync-v1` 的 facial 已裁短、audio 仍保留
原长，混用会在 `1_wayne_0_118_118` 人为制造约 3.8 秒的音频/表情错位。失败的 20 段
局部构建已可恢复归档；正式 `sync-v2` 改为从 legacy 原始 audio/facial/sem 读取，并始终
从 228 通道原始 BVH 提取 canonical 141 通道，没有通过放宽校验掩盖错位。

| 阶段 | 结果 |
|---|---|
| 回归测试 | 39/39 通过 |
| canonical BVH | train/val = 416/52；无排除 |
| motion cache | train/val = 38468/4609 samples |
| HuBERT cache | train/val = 38468/4609 samples |
| train temporal manifest | `5c1bb1c19c809f92bce38c8a64494f047a03c4beca9926660c5639cb19f9fd5f` |
| train motion cache | `d802132720b44a37ab3d27f7a6b595cc` |
| val temporal manifest | `a6f90f3484342e775f7d204397c9d837089449423e3597870013e1e4beee0b138` |
| val motion cache | `4339a8a0c030437b86cde2917acc91ff` |
| 单批次 smoke | epoch 0 完成；MSE 1.12944，PCK 0.62287；checkpoint 有限且绑定正确 |
| 5-epoch pilot | 5/5 完成；无 NaN/OOM；GPU 训练期约 87%–100% |
| pilot 最佳验证 | epoch 3：MSE 0.13184，PCK 0.94879，SRGR 0.94722 |
| pilot 末轮验证 | epoch 4：MSE 0.15446，PCK 0.93911，SRGR 0.93401 |
| checkpoint 审计 | `ckpt_e004.tar`：2216 tensors、469356538 values、无非有限值，配置/缓存/HuBERT 绑定正确 |

pilot 在 epoch 3 后有轻微回退，所以若纯输出验证通过，后续正式训练也不能只取最后一轮；
必须保留并依据验证指标选择 best checkpoint。当前 pilot 主进程已结束，GPU 空闲。

## 验证状态和放行标准

- 本地 39 项回归测试全部通过，包含 canonical 通道、原作者 `spine_neck_141` 映射、
  temporal alignment 与真实 Trainer 前向/反向检查。
- canonical `sync-v2` 全量缓存、HuBERT 特征、单批次 smoke 和 5-epoch pilot 均已完成；
  checkpoint 中的数值与缓存身份绑定已通过独立审计。
- 尚未完成两项决定性验证：关闭全部人工后处理的 24 帧重叠顺序推理，以及无前缀首窗口
  推理。因此当前数字只能证明训练管线健康，不能证明小臂快速旋转已从模型根部消失。
- 服务器数据盘当前仅余约 35 GB。按现有 checkpoint 体积和保存方式直接跑 500 epochs
  有占满磁盘风险；正式训练前必须先制定保留策略或扩容，不能直接开跑。

执行顺序固定为：canonical 缓存预检 → 单批次 smoke → 5-epoch pilot → 两种纯输出验证。
五轮准入必须同时满足：无 NaN/OOM；tail loss 有限且非零；验证 MSE/PCK 不崩溃；关闭
所有安全后处理的顺序推理在窗口 1392/1447 及新增长片段中不再出现快速小臂翻转；动作
不能因抑制尖峰而变成低动态匀速插值。通过后仍需用户明确确认，才允许建立新的 500
epochs 正式实验。

## 2026-09-02 纯输出准入结果与收敛探针

服务器首先删除了四类已确认可重建产物：本轮已审计的 smoke checkpoint、失败的局部
sync-v2 构建、预检临时目录和 temporal-alignment smoke 输出。释放约 7.74 GB，数据盘
可用空间由 36,536,971,264 bytes 增加到 44,275,412,992 bytes。原始数据、legacy/sync-v1
对照缓存、sync-v2 正式缓存、所有历史正式实验，以及 pilot 的
`ckpt_e004/latest/mse_best/pck_best` 均未删除。

在 `transition_blend=0`、角速度限制为 0、局部平滑为 0 的条件下，完成固定 100 窗口、
5 条连续链的纯模型输出验证。结果明确不满足五轮准入标准：

| checkpoint / 条件 | rotation MSE | PCK@0.5 | vel / acc / jerk 相对 GT | 手臂边界 P99 / max（°/帧） | 异常率 |
|---|---:|---:|---:|---:|---:|
| epoch 4，预测前缀 | 0.22378 | 0.82783 | 4.24 / 5.57 / 6.31 | 167.39 / 178.99 | 11.58% |
| epoch 3 PCK-best，预测前缀 | 0.18804 | 0.86406 | 4.39 / 5.90 / 6.68 | 157.29 / 178.93 | 12.24% |

最坏事件集中在 `LArm1`，GT 同位置通常只有约 0–32°/帧。为了区分“预测前缀累积漂移”
与“局部条件映射尚未学会”，又增加了只用于诊断的 GT-prefix 顺序推理。95 个有前缀边界
中，已知 24 帧与 GT 的 RMS 精确为 0，但未来区仍出现 179.79°/帧峰值，速度/加速度/
jerk 仍为 GT 的 4.47/5.41/5.58 倍。由此可排除“主要只是 exposure bias”的解释；当前
模型在五轮时即使得到正确前缀，也没有学会自然的局部连续运动。

证据文件：
[epoch 4 顺序报告](../../bvh_output/root_motion_validation/preflight_seq_report.json)、
[epoch 3 PCK-best 顺序报告](../../bvh_output/root_motion_validation/preflight_seq_pckbest_report.json)、
[预测前缀与 GT 前缀诊断](../../bvh_output/root_motion_validation/prefix_exposure_bias_report.json)。

因此 500 epochs 继续保持阻断。为了确认同一损失方向是否会随训练收敛，而不是盲目改参，
已从经过审计的 epoch 4 `latest.tar` 原位续训到总计 20 epochs；所有损失权重、缓存、seed、
batch、无后处理配置均保持不变，只新增保存 `ckpt_e009/e014/e019` 的有界收敛观察点。
启动前 checkpoint 无非有限值，sync-v2/HuBERT 绑定与代码哈希全部通过，启动时可用空间
44,188,352,512 bytes。循环任务 `diffsheg-20` 每 30 分钟只读监控，完成后按同口径比较
epoch 9/14/19；若时序峰值没有形成明确下降趋势，就停止该方向并回到损失/训练契约设计，
不延长到 500 epochs。

## 2026-09-02 20-epoch 收敛探针结论

有界训练已正常完成至 epoch 19。`ckpt_e009`、`ckpt_e014`、`ckpt_e019`、`latest`、
`mse_best` 与 `pck_best` 均通过完整张量遍历；每个文件包含 2216 个 tensor、
469,356,538 个数值，未发现 NaN/Inf。`latest` 与 `mse_best` 指向 epoch 19，
`pck_best` 指向 epoch 16。缓存、HuBERT、配置和代码哈希绑定仍与 sync-v2 一致。

标准窗口验证在 epoch 19 达到 MSE 0.06682、PCK 0.96252、SRGR 0.96095，但关闭所有
人工 blend、限速和平滑后的长链顺序推理没有同等好看，说明普通窗口验证不能替代真实
部署协议。相同 100 窗口、5 条连续链的结果如下：

| checkpoint | rotation MSE | PCK@0.5 | vel / acc / jerk 相对 GT | 手臂 P99 / max（°/帧） | 异常率 |
|---|---:|---:|---:|---:|---:|
| epoch 4 | 0.22378 | 0.82783 | 4.24 / 5.57 / 6.31 | 167.39 / 178.99 | 11.58% |
| epoch 9 | 0.17315 | 0.86752 | 3.63 / 4.28 / 4.70 | 143.97 / 176.73 | 10.79% |
| epoch 14 | 0.18960 | 0.82907 | 3.26 / 4.19 / 4.58 | 140.69 / 175.23 | 5.53% |
| epoch 16 PCK-best | **0.14403** | **0.87565** | 3.05 / 3.98 / 4.36 | 138.62 / 179.09 | 3.95% |
| epoch 19 latest/MSE-best | 0.20241 | 0.83340 | **2.59 / 3.27 / 3.51** | **104.04** / 175.60 | **3.03%** |

结论不是“训练无效”：典型时序噪声和异常发生率随训练明显下降，证明 temporal/tail loss
方向有效。但所有候选仍保留约 175–179°/帧的稀有 `LArm1` 翻转，因此仅增加训练轮数
没有完成根治。epoch 16 是当前贴合度候选，epoch 19 是当前平滑度候选；两者都不能在
没有视觉复核和稀有翻转修复前直接定为论文最终默认值，500 epochs 继续阻断。

完整汇总：
[收敛探针对比](../../bvh_output/root_motion_validation/convergence_probe_summary.json)、
[epoch 9](../../bvh_output/root_motion_validation/convergence_e9_rootpure_seq_report.json)、
[epoch 14](../../bvh_output/root_motion_validation/convergence_e14_rootpure_seq_report.json)、
[epoch 16 PCK-best](../../bvh_output/root_motion_validation/convergence_pckbest_e16_rootpure_seq_report.json)、
[epoch 19](../../bvh_output/root_motion_validation/convergence_e19_rootpure_seq_report.json)。

下一步应围绕稀有 `LArm1` 翻转做针对性的损失/表示层修复，并用 epoch 16 与 epoch 19
制作同片段视觉对比；不应把“标准验证指标继续下降”解释成可以直接延长到 500 epochs。

## 2026-09-12 稀有翻转定位与四帧前视方案

对 epoch 16 与 epoch 19 的相同 100 个纯输出顺序窗口逐帧复算 SO(3) 测地角速度后，
异常位置呈现明显的窗口末端聚集，而不是主要聚集在 24→25 帧释放边界：

| checkpoint | 手臂事件 >60°/帧 | 释放位置 offset 0 | 自由段末端 offset 9 |
|---|---:|---:|---:|
| epoch 16 PCK-best | 159 | 11 | 79 |
| epoch 19 MSE-best | 113 | 11 | 67 |

两个候选的最坏 40 个事件几乎都来自 `LArm1`。epoch 16 的 offset 9 P99 为
153.99°/帧，epoch 19 为 128.17°/帧；作为对照，offset 8 分别为 87.98 与
39.98°/帧。完整事件、GT 同位置速度和欧拉角前后值保存在
[翻转位置报告](../../bvh_output/root_motion_validation/flip_cause_report.json)。增加训练轮数
降低了常见噪声，但仍有明显末端异常聚集；这支持右侧上下文不足的待验证假说，不证明
唯一根因。此处推理实际使用 RK4、50 steps，不是一步 FM。

原论文 [DiffSHEG](../../article/DIFFSHEG.pdf) 明确采用 axis-angle，并在 FOPPAS 的最后两个
采样步骤只对交叠区做线性混合。该机制针对窗口入口不一致；它不约束当前发生在自由段
末端、随后会被直接提交到长序列的翻转。因此本轮不把切换 6D 或扩大人工 blend 当作首选
解释，而采用“右侧上下文后再提交”的结构修复：继续使用现有 34 帧 sync-v2 缓存，改为
20 帧已知前缀 + 10 帧正式提交 + 4 帧只训练但不提交的前视。下一窗口复用上一窗口的
第 10–29 帧，明确排除末尾 4 帧，避免未提交预测泄漏到条件前缀。

该协议不增加单次模型输入长度或缓存体积；在 15 FPS 流式场景增加 4/15 秒（约 267 ms）
前视延迟。训练的向量场、x0、速度、加速度、jerk 和 worst-tail 仍监督全部 14 个未知帧，
验证保真指标只统计真正提交的前 10 个未知帧。所有 release blend、角速度限制和局部平滑
继续关闭，所以若通过，改进属于模型与窗口契约，不是后处理效果。

代码已加入失败前置检查、lookahead-aware 前缀切片、提交区指标口径及历史 checkpoint
配置绑定；42 项本地回归测试通过，训练与验证命令解析通过。新实验仅开放单批次 smoke
和 5 epochs pilot：`beat_FM_aa_x0_aligned_sync_v2_lookahead4_pilot_v1`。500 epochs 仍保持
阻断；只有 lookahead pilot 在相同 100 窗口中显著降低提交区 `LArm1` 峰值且不损害
MSE/PCK/动作幅度，才讨论更长的 20-epoch 收敛探针。

## 2026-09-21 服务器空间清理

清理前确认没有 `runner.py` 或训练进程。数据盘 `/root/autodl-tmp` 为 550 GB，已用
515 GB、可用 36 GB（94%）；项目中 checkpoint 占 402 GB。核验目标均位于
`/root/autodl-tmp/DiffSHEG/checkpoints/beat` 后，删除了 150 个定期编号的
`ckpt_e*.tar` 中间快照，共 280,640,165,532 bytes，并删除三个已完成使命、可重建的
模型目录：

- `beat_FM_aa_x0_aligned_sync_smoke_v1`
- `beat_FM_aa_x0_aligned_sync_pilot_v1`
- `preflight_FM_x0_safe_20260830`

清理后数据盘已用 238 GB、可用 313 GB（44%），checkpoint 目录降至 125 GB。
另删除系统盘 `/root/.cache/pip` 的 2.8 GB 可下载缓存，系统盘占用由 73% 降至 64%。
服务器上的删除不可直接恢复，但每个保留实验的 `latest.tar`、`mse_best.tar` 和
`pck_best.tar` 未动；`beat_FM_aa_x0_aligned_sync_v1` 与
`beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1` 的三类关键文件均通过非空检查，sync-v2
train/val motion manifest 也仍存在。原始数据、三个 BEAT cache、HuBERT 特征、日志、
结果目录和 Hugging Face 缓存全部保留。

## 2026-09-21 新 GPU 实例：lookahead4 有界试训

新实例 SSH 端口为 `42573`，凭据仅用于临时会话，不写入仓库。硬件实测为 RTX 4090，
驱动报告 49,140 MiB 显存；PyTorch 2.1.0+cu121，CUDA 可用。启动前数据盘空闲约
307 GiB，没有在运行的训练。沿用数据盘与 canonical sync-v2，无需重建缓存。
train/val 各 38,468/4,609 个运动及 HuBERT 样本、时间轴 manifest、统计量和绑定全部通过。

同步前的远端源码备份为 `backups/lookahead4_20260921/before.tar`；同步后哈希与本地一致。
本地 42 项回归通过。单批次 smoke 完成：MSE 1.160671、PCK 0.617553；首窗 MSE
1.176160、PCK 0.604036。`latest.tar` 的 2,216 个张量全部有限，epoch=0，20+10+4
配置和两个缓存 ID 均匹配。该检查仅证明真实训练/验证/保存链路可用，不代表质量达标。

02:36（北京时间）启动全新 5-epoch pilot，batch=256、seed=1234，全部人工后处理为零。
不复用旧 24+10 checkpoint，不延长至 500 epochs。保存
[启动审计](../../bvh_output/root_motion_validation/lookahead4_launch_audit.json)。
后续按原定 100 窗口验证，并追加新旧协议共同物理时间范围的比较，避免窗口边界错位。
共同范围统计器用 GT 在两种协议下自检，980 帧上 MSE=0、PCK=1、时序/幅度比=1。

注意：窗口末端异常聚集支持“右上下文不足”的假说，但尚不能单凭聚集位置断言唯一根因。
本轮只有验证结果支持后，才能考虑更长训练；旧编号 checkpoint 已清理，历史对比复用
已下载的原始输出和仍保留的 best/latest，不再引用服务器上已删除的编号文件。

### 五轮训练终态

02:43 完成 755 steps，末段 loss=382.81；无 OOM、NaN 或崩溃。
每轮 512 样本的带 GT 前缀验证与 64 首窗验证如下（不是自回归长序列质量）：

| epoch（从 0 计） | 条件 MSE | 条件 PCK | 首窗 MSE | 首窗 PCK |
|---|---:|---:|---:|---:|
| 0 | 0.163206 | 0.915558 | 0.215306 | 0.855288 |
| 1 | 0.133681 | 0.940243 | 0.200068 | 0.872272 |
| 2 | 0.126452 | 0.946480 | 0.173710 | 0.878647 |
| 3 | 0.142658 | 0.949921 | 0.167383 | 0.874785 |
| 4 | 0.142469 | 0.949152 | 0.168612 | 0.878344 |

`latest` 与 `ckpt_e004` 在 epoch 4，`mse_best` 在 epoch 2，`pck_best` 在 epoch 3；
四者各 2,216 张量全部有限，缓存和 20+10+4 绑定通过。
[checkpoint 审计](../../bvh_output/root_motion_validation/lookahead4_checkpoint_audit.json)。
按预定固定训练预算选择 epoch 4 做连续输出消融，不事后挑选最好看的 checkpoint。
`ckpt_e004.tar` 已下载且本地重新加载通过，SHA-256：
`18446932fd3a7cbb965eb050509f1156163e5c4e195929e97b53bcef6f6af61a`。
[训练日志](../../logs/train_beat_FM_aa_x0_aligned_sync_v2_lookahead4_pilot_v1.log)。

部署边界：本轮准入仅覆盖固定 34 帧缓存的顺序推理和显式提交区拼接。
`test_arbitrary_len` / `test_custom_aud` 的最后窗口仍整段追加，尚未排除终末 4 个
lookahead 帧；不能把这两个自由音频入口视为已验证的 20+10+4 成品。应在更长训练前
补齐终末帧/音频裁剪契约和短尾窗口测试。本轮视频从原始缓存窗口按提交契约生成，
不使用这些入口，且音频截到相同帧时长。

### 100 窗口纯输出：不放行更长训练

02:48 完成同一 `0:20,1000:20,2000:20,3000:20,4000:20` 的顺序推理，
100 个动作、表情、音频文件均下载。音频与历史 GT 逐窗完全一致，动作和表情前缀
重叠 RMS 均为 0，所有数组有限。对比使用五条链共同的 `[24,220)` 物理帧，合计
980 帧，避免新旧前缀长度不同导致统计时间范围偏移。

| 同一时间范围指标 | 旧 5 轮 epoch 4 | 新 lookahead4 5 轮 epoch 4 | 旧 epoch 16 | 旧 epoch 19 |
|---|---:|---:|---:|---:|
| 旋转 SO(3) MSE | 0.234006 | **0.264329** | 0.149857 | 0.213768 |
| PCK（0.5 rad） | 0.820756 | 0.822036 | 0.870994 | 0.825923 |
| 速度 / GT | 4.159 | **4.750** | 2.930 | 2.484 |
| jerk / GT | 6.185 | **7.648** | 4.103 | 3.326 |
| 动作幅度 / GT | 1.102 | **1.518** | 1.055 | 1.274 |
| 手臂全部步进 >60°/帧比率 | 3.923% | 3.333% | 2.103% | 1.564% |
| 手臂最大步进 °/帧 | 178.990 | **179.813** | 179.090 | 175.602 |
| 表情系数 MSE | 0.014092 | **0.011450** | 0.017753 | 0.015236 |

来源：[共同范围统计](../../bvh_output/root_motion_validation/lookahead4_common_support.json)。
“全部步进异常率”与旧报告“边界邻域峰值异常率”分母不同，不得混用。
新方案部分异常计数和表情误差改善，但没有降低最坏翻转，MSE、jerk 和幅度过冲退化。
按原准入条件，**E-017 未通过；不延长到 20 或 500 epochs，也不修改默认推理参数**。
一次 seed、五条短链不能作为一般化结论，但已经足以阻断本配置的昂贵长训练。

[新方案提交区位置报告](../../bvh_output/root_motion_validation/lookahead4_flip_report.json)
共有 255 个手臂 >60°/帧事件：offset 0 为 87 个，offset 1 为 50 个，offset 9 为 21 个。
端点问题未消失，而是转为更严重的条件交界不稳定；单纯增加右上下文不构成根治证据。
因此追加同 checkpoint、同 100 窗口的 GT-prefix 对照，仅用于定位，不启动新训练。

可视化按 canonical 通道回写；根/未建模腿部固定，未增加平滑或速度限制。
GT 回写与源 BVH 的最大旋转误差小于 0.000184°。视频仅显示骨架手势，不是人脸效果：

- [Wayne 正常速度](../../bvh_output/root_motion_validation/lookahead4_visual/chain_0/comparison_fullspeed.mp4)
- [Wayne 4 倍慢放](../../bvh_output/root_motion_validation/lookahead4_visual/chain_0/comparison_slow4x.mp4)
- [Solomon 正常速度](../../bvh_output/root_motion_validation/lookahead4_visual/chain_3/comparison_fullspeed.mp4)
- [Solomon 4 倍慢放](../../bvh_output/root_motion_validation/lookahead4_visual/chain_3/comparison_slow4x.mp4)

正常速度各 14.67 秒；慢放截取源 7–10.5 秒且静音，避免人为拉伸语音。视频明确标注
新旧训练预算不同；同预算比较应看上表的两个 epoch 4，而不是凭旧 epoch 16/19 视频排名。

### GT-prefix 定位：前缀误差累积不是唯一原因

追加的同 checkpoint、同 100 窗口真实前缀对照已完成。只统计提交区，时序统计排除
5 个无前缀首窗，不把 teacher-forced 窗口拼接成伪连续序列。

| 指标 | 使用自己预测的前缀 | 使用 GT 前缀 |
|---|---:|---:|
| 提交区 SO(3) MSE | 0.261946 | 0.107914 |
| 提交区 PCK | 0.823766 | 0.945383 |
| 提交区 jerk / GT | 6.933 | 4.770 |
| 手臂边界邻域最大值 °/帧 | 179.813 | 179.978 |
| 手臂边界邻域异常率 | 12.500% | 12.632% |

来源：[预测/真实前缀对照](../../bvh_output/root_motion_validation/lookahead4_prefix_exposure_bias.json)。
GT-prefix 的已知区与目标完全一致，但仍有极端翻转。因此前缀误差累积解释一部分保真
退化，却不是旋转尖峰的充分解释；仅 scheduled sampling 或单纯延长训练都没有被本次
证据放行。下一步应以当前 checkpoint 离线复现尖峰，检查 axis-angle 路径/归一化、
局部 SO(3) temporal loss 与条件入口损失是否真实约束到该事件，再制定单变量小实验。
不得把“GT-prefix PCK 很高”解释为问题已消失。

### 收尾与服务器

42 项核心回归复跑通过；新增共同范围 GT 对照与前视排除自检通过，工作台链接检查
为 0 个失效链接。两段正常速度视频均为 440 个编码帧、14.67 秒，带同期音频；
慢放明确静音。渲染中间帧不进入 Git，原始输出与本轮 checkpoint 已本地保存。

全部 GPU 工作结束后，实测 GPU 利用率 0%、显存 1 MiB，没有训练/缓存构建进程；
数据盘仍空闲约 293 GiB。按用户此前空闲关机授权执行当前端口 `42573` 的关机操作。
新实例不提供 `/sbin/shutdown`，其平台 `/usr/bin/shutdown` 实际终止 supervisor；
核验 PID/完整命令后执行该关机步骤，省略脚本附带的 Trash 删除以保护无关数据。
SSH 会话随后断开；云平台网关端口可能仍接受 TCP，不能把端口可达当成实例仍开机。
平台计费状态尚未通过控制台验证，不能声称账单已停止。详见
[关机审计](../../bvh_output/root_motion_validation/lookahead4_shutdown.json)。
