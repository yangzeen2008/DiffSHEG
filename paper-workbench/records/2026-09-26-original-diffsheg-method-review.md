# 原版DiffSHEG的方法核对与基线优先级

记录：R-2026-09-26-037；来源/代码复核，不是新实验。用户询问“论文原文是怎么做的，我们用他的方法也不行吗”。本轮核对论文、官方仓库、已保存上游Git对象及当前配置；零训练/推理，无检查点下载或服务器操作。

**结论：原方法可以复现，当前证据不能断言它不行。近期失败属于修改后的FM训练或离线目标，不是原版DiffSHEG完整流程的失败。下一工作优先核验官方基线身份和恢复条件，暂停继续设计残差标签。**

## 一手来源

- [原论文v2](https://arxiv.org/html/2401.04747v2)：3.4训练、3.5长序列、4.2训练规模、附录B采样与H局限。
- [官方仓库](https://github.com/JeremyCJM/DiffSHEG)及[BEAT推理脚本](https://github.com/JeremyCJM/DiffSHEG/blob/main/inference_custom_audio_beat.sh)。
- 本地`upstream/main`指向`3ebf3058f48cba3da9146afb7623e9ec1ab9e9a5`（2024-04-30）；这是本地固定版本，不宣称远端HEAD已通过API核验。

论文训练使用噪声预测、速度匹配及Huber重建损失；长序列依赖推理期FOPPAS，而非训练期固定历史前缀。FOPPAS把RePaint用于DDIM，末两步对重叠区融合；BEAT报告1000轮、batch2500。原文也承认数据噪声可能被生成模型学到，并非保证完全无抖动。[论文3.4–4.2及附录H](https://arxiv.org/html/2401.04747v2)

官方BEAT音频脚本使用34帧窗口、4帧重叠、`ddim25`与`jump_n_sample=2`。`ddim25`是所选扩散网格，存在重采样时不能直接声称每窗只有25次网络求值。[官方脚本](https://github.com/JeremyCJM/DiffSHEG/blob/main/inference_custom_audio_beat.sh)

## 代码确认的关键差异

| 项目 | 固定上游原版 | 当前近期FM实验 |
|---|---|---|
| 训练目标 | 扩散噪声预测及辅助损失 | Flow Matching速度场及额外时序项 |
| 历史条件 | 原论文方案不在训练期固定前缀 | 显式20帧历史条件、无历史混合训练 |
| 采样 | DDIM、RePaint协调/重采样 | RK4/50、线性FM路径覆盖已知区 |
| BEAT窗口推进 | 34帧、重叠4帧的官方音频入口 | 20已知+10提交+4前视的诊断协议 |
| 融合 | 原版采样器内置末步重叠融合 | 近期纯输出实验`fm_transition_blend=0` |
| 证据 | 论文完整系统、官方发布权重入口 | 有界试训及开发诊断，不是等预算完整复现 |

当前配置见[远程E140配置](../../bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json)：`flow_matching=true`、`fm_solver=rk4`、`fm_sample_steps=50`、`fm_prefix_condition=true`、`fm_prefix_frames=20`、`fm_future_lookahead_frames=4`、融合/限速/平滑关闭。配置中的`addBlend=true`是扩散路径的选项，不能据此说当前FM启用了原版融合。

本地三个文件的Git blob与固定上游完全相同：

| 文件 | blob |
|---|---|
| `models/gaussian_diffusion.py` | `11dea38c93813224b1d2e5d1a6589816e28f517f` |
| `models/scheduler.py` | `b8c9c5d22121158617270bee6efd6ab8a1932ab6` |
| `inference_custom_audio_beat.sh` | `b7f3eac3af2277be56b620a9e5281f07a2acf459` |

但`models/transformer.py`与`trainers/ddpm_beat_trainer.py`相对上游已有修改。因此恢复原版不能仅凭一个`flow_matching=false`开关就宣称完全等价，也不覆盖当前工作区。

## 修正上一轮门槛的适用范围

上游`trainers/ddpm_beat_trainer.py`的长音频逻辑设`window_step=n_poses-overlap_len`，把上一输出尾部作为下一窗已知区；中间窗口仅输出前`window_step`帧，最后窗口输出全部。对应固定上游自定义音频入口1257、1295–1297、1305–1314行。**尾部重叠尚未提交，可以由下一窗融合修订；已提交帧不会被回写。**

因此，E146的`require_self_history`是当前20+10+4硬前缀协议的必要检查，**不是所有长序列算法的通用准入条件**。原版FOPPAS应检查已知区的来源、暂缓提交/重叠区的所有权、最终物理时间轴和真实边界质量，而不是强求融合后的重叠等于上一窗尾部。E145自身未按其硬前缀协议传递状态的失败仍成立，不能据此否定FOPPAS。

同样，官方采样器自身的融合属于其完整方法定义。关闭融合可以做单独消融，但“禁止所有融合”的评估不能替代原版完整结果；额外输出平滑仍应另列。完整方法与消融均需在相同音频和物理帧上评价。

## 现在应该做什么

1. **先恢复可信的官方基线身份。** 官方README提供权重入口；核对检查点、原统计量、关节布局、音频条件与源码版本，优先做小规模推理，不先重训1000轮。本地`beat_DDPM_v1/v2`有旧检查点，但其命名与测试`opt.txt`不能证明是官方权重或匹配当前缓存，见[既有来源审计](2026-09-25-legacy-fgd-provenance-audit.md)。
2. **运行原版完整FOPPAS的有界对照，再拆分融合/重采样。** 具体音频、预算、版本及输出提交口径须先固定；使用原统计与表示解释官方权重，不能直接换成当前principal缓存统计。跨模型比较可对齐共同物理动作，不强迫两者使用同一窗口推进。
3. **再判断FM要迁移哪一部分。** FOPPAS的扩散加噪、去噪、重采样系数不能原样套到FM线性输运路径；可以研究相应的状态协调思路，但需独立实现/验证。若目标是先得到可用系统，完整原版本身就是可选路线；若目标是论文中的FM改进，则它是必须补齐的对照。

当前尚无可核验的同数据、同统计、同完整推理定义下的官方基线结果，故不能断言“原方法也失败”，也不能保证“一换原版就一定解决”。本轮只调整下一工作的优先级与方法边界，不自动启动长训练、封存评估或大文件下载。
