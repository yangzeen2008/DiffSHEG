# C-010 v614 · 物理帧时间多尺度生成的原始证据筛查

2026-11-12。**核验的两篇物理时间多尺度原文均未在同一生成消融中同时报告 jerk 与绝对动作幅度。** 预设存在性命题在这两篇的限定审查内未获支持。纳入 FreqMo 和 PyraMotion，按题名、别名与原文标识对 C010_CURRENT 和工作台 records 排重。既有 FreqFM、FreqFlow、普通未加权 FFT 项、有色先验及旧 AR(1) 的判定继续适用。本轮用原文、正式附录配置和数值表，未复跑作者程序。[旧频域方法审查](2026-11-08-c010-frequency-method-screen.md) · [本轮前件 v613](2026-11-12-c010-results-discussion-draft-v613.md)

## FreqMo · 重建导数收益与生成消融是两组证据

arXiv v1 的 §3、式 (1)–(3) 和算法 1–2 在物理帧编码器下采样后的时序潜变量上做多层小波，再用共享码本作从粗到细的残差量化。默认编码器下采样 4 倍、5 层 db2，生成器由文本条件的双向掩码模型联合预测各尺度，推理做 12 次迭代细化。分析与逆变换的精确可逆性在量化、生成和动作解码以前成立。原文表 3 的层级频段与图 6 的动作频谱属于不同测量对象，不能直接折算成当前 15 Hz 腕部频段。[FreqMo 原文 §3–4](https://arxiv.org/html/2610.03012v1)

- 表 4 组 1 中，时域配置 (c) 与完整配置都勾选多尺度和残差，完整配置额外勾选 wavelet。FID 从 0.064 降到 0.040。这是可用的生成对照，但该组只给 FID。表 3 的逐带移除同样只报告 FID。
- 表 2 是表示重建。相对 RQ-VAE₆，FreqMo 的加速度误差 2.41→2.15、jerk 误差 586→532（下降约 9.22%）、HF-RMSE 0.024→0.012，MPJPE 却从 28.7 升到 29.5。token 从 294 降到 106，码本从 6 降到 1，表示和量化条件均变了。高频误差与功率谱保真不直接给出同腕绝对幅度误差。
- 两张表没有共同给出固定生成样本上的段内 jerk、整窗及块内绝对幅度、表情和语音／跨模态协调。原文的计算配置与质量效率图也不足以给出当前等 NFE 实施代价。上述缺项与表 2 已观测到的 MPJPE 退化分别保留。[FreqMo 表 2–4、图 6 与图 8](https://arxiv.org/html/2610.03012v1)

## PyraMotion · 物理帧金字塔有语音生成对照，缺少同例 jerk／绝对幅度

NeurIPS 原文 §3.1、式 (2)–(4) 用时序卷积金字塔和共享码本表示 55 个关节的 Rot6D、100 个 FLAME 表情系数、接触和全局平移。§4.1 为 BEAT2 Standard Speaker 2。正式附录 YAML 写明 pose_fps=30、pose_length=64、stride=20、pre_frames=8、vae_layer=4，另有 VAE 测试长 32、步幅 20。配置给出发布入口的口径，不将其追认为每个消融的运行回执。[PyraMotion 原文](https://proceedings.neurips.cc/paper_files/paper/2025/file/ca6403397d60b7dbf9c7158a1c19094a-Paper-Conference.pdf) · [正式附录](https://proceedings.nips.cc/paper_files/paper/2025/file/ca6403397d60b7dbf9c7158a1c19094a-Supplemental-Conference.zip)

- 表 2 的 w/o TCN Encoder→完整模型报告 FGD 5.178→4.612、脸部 MSE 7.607→7.176、LVD 7.589→7.270。BC 点估计 7.436→7.420，表内 BC 的 p 值栏为 >0.1。Diversity 12.439→13.42，是不同片段间的 L1 距离。删除 TCN 编码器也会改变时序特征提取，无法把变化只归因于独立频带。
- 表 3 的均值融合→注意力融合是重建比较。上身 JRMSE 2.972→2.955，手部 4.818→4.662，全局 JRMSE 4.103→5.129。表 5 的 3→4 层全局 JRMSE 也上升（5.021→5.129）。表 3 与表 5 报告的上身值按各自表保留，未混用。
- 表 4 的跨模型推理用时 EMAGE 为 22±1.143 秒、PyraMotion 为 41±1.822 秒，约 1.86 倍，不能归为单一模块开销。§5 的人评为完整模型间自然度比较。BC 是语音与动作节拍代理，脸误差是独立重建度量，原表未单列同例表情—手势配对质量。表 2 没有三阶差分或同例绝对运动幅度，附录中核对了配置、说明和目录，未将视频外观当作定量补证。[PyraMotion 表 2–5、§4.2 与 §5](https://proceedings.neurips.cc/paper_files/paper/2025/file/ca6403397d60b7dbf9c7158a1c19094a-Paper-Conference.pdf)

## 下一步

最接近单因素的是 FreqMo 表 4 的 wavelet 开关，但它只提供 FID。迁移前先检验一个可证伪的边界问题。用当前已知／提交／前视帧划分，在精确算术下比较同一层 db2 的全窗和各段局部分析／合成。固定总系数数和帧域输入，使用等增益重建作对照，再只改高频增益。以单位脉冲探测未提交帧是否影响已知或提交帧，同时记录段局部周期边界可能引入的同段首尾耦合。这个测试仅约束候选算子的时间支持。

本轮的外部论文收益、退化及缺项不改变当前 I/AT 的 8670 项原成本、三个 REGRESSION_STOP 或 v613 的配对统计边界。未启动模型、动作测量、训练、研究主机或实验分配。真实自然度、协调、原 neural 最终 RNG/flags 以及当前 FM 抖动的模型成因仍未知。[讨论 v5](2026-11-08-c010-results-discussion-draft-v5.md)

[逐项原表记录](../../logs/c010_FM_physical_time_multiband_primary_screen_JSON_20261112_v1/primary_contrasts.csv) · [原文绑定与判定](../../logs/c010_FM_physical_time_multiband_primary_screen_JSON_20261112_v1/evidence.json)
