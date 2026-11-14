# 官方 DiffSHEG 与 FM E9 滚动评价准备

2026-11-14。已为官方发布权重与 FM E9 冻结同口径验证面板、随机种、输入、评估器和本机运行预算。两份权重均已在 CPU 严格加载。实际 GPU 生成及指标留待执行。

## 面板与模型

依据经过核验的 BEAT 验证集逐窗索引，在两份检查点共有的 Scott（ID 2）与 Lawrence（ID 4）中各选两段。先从候选池排除与 R-016／R-017／R-052 保留链或既有诊断范围重叠的整段录制，再按 `SHA256(official-e9-rolling-v1|源片名)` 各取前两段。选择只使用来源元数据。每段的共同评价区间为源时间轴第 `[100,280)` 帧，15 FPS，固定推理种子 `144123`、`244123`。进入评价的是四段录制，两个种子作为录制内重复。

| 说话人 | 源片 | 缓存行（含两端） |
|---|---|---:|
| Scott | `2_scott_0_93_93` | 1604–1619 |
| Scott | `2_scott_0_92_92` | 1548–1563 |
| Lawrence | `4_lawrence_0_94_94` | 4079–4094 |
| Lawrence | `4_lawrence_0_90_90` | 3669–3684 |

官方使用归档的 `fgd_best.tar`（epoch 999）、发布统计和固定上游源码。FM 使用 `ckpt_e009.tar`（E9）、其绑定配置及训练统计。两份权重的文件 SHA-256 与历史共同身份审计一致，FM 编码器状态哈希也通过回读。当前工作区有四个源码文件的哈希与 E149 不同，已按本轮入口重新冻结实际依赖；E149 的数值结论仍按其原协议引用。官方训练片清单和双方训练预算未匹配，结论范围限定为这两套系统的验证面板描述。 [共同身份依据](2026-09-27-official-shared-speaker-replication.md) · [源片映射](2026-09-25-val-source-index-map.json) · [一次性链](2026-09-25-v5-independent-holdout-selection.md)

## 共同时间轴与评价

- 两方在同一物理窗起点使用同一预计算 Mel、16 kHz HuBERT 与说话人条件。64 个缓存行逐窗核对原始 WAV、BVH 和面部 JSON，确认输入和标签在同一时间轴。生成读取条件包，CPU 评分读取单独的标签与反归一化统计包。
- 官方保留 FOPPAS 的 DDIM25、jump3、n_sample2 和 34 帧窗口／4 帧重叠。FM 使用 RK4/50、20 帧自身历史、10 帧提交及 4 帧前视。首窗均从空历史开始。第一个 30 帧及后续共同 150 帧分别报告。两方各保留原生采样路径，输出不另加平滑、限速或接缝后处理。每个起点以种子基数加链内 10 帧网格索引，随机路径仍取决于各自采样器。
- 共同 SO(3) 指标包括姿态 RMS、0.5 rad PCK、手臂及手指的速度、幅度与 jerk，分别报告共同接缝和段内支撑。表情报告整体及嘴／颌、`jawOpen`、上脸等系数组结果。输出每段每种子、每段合并种子及源片配对差值。全段使用相同物理支撑，原始录制作为汇报单位。两种子距离、同步采样时间及根网络调用数也记录。FGD、音唇同步、感知偏好和端到端延迟需各自另测。

## 本机执行与核验

准备入口为 [official_e9_rolling.py](../../assets/official_e9_rolling.py)。当前冻结产物为 [协议](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2/protocol.json)、[生成条件](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2/conditions.npz)和[评分参考](../../bvh_output/official_diffsheg/official_e9_rolling_val_v2/score_reference.npz)。已通过两种滚动拼接映射、共同边界模板、GT 对自身零误差及 PCK=1、SO(3) 角误差独立 SciPy 校验。CPU 准备和权重加载均没有执行模型前向。

正式执行时，从仓库根目录运行以下命令，结果写入新目录。官方与 FM 各在独立进程串行运行，再执行 CPU 评分。上限分别为 240、900、90 秒，预检要求 6 GiB 可用显存，单进程 CUDA 分配上限 4 GiB。两方各重放一个首窗并核对模型状态，结果同时保存实际 NFE 和采样时间。任何阶段失败将阻止后续评分，失败目录保留日志。

```powershell
.\.venv\Scripts\python.exe assets/official_e9_rolling.py run --run-directory bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01
```
