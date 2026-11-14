# C-010 v583 · 语音口型同步评分的时间口径与迁移边界

更新于 2026-11-12。**SyncNet 的带符号偏移、最小距离与置信度是三个读数。仅凭 Wav2Lip 汇报的两项分数，无法恢复偏移方向或大小。** 这消除了直接用口颌系数粗糙度、LSE-D 或 LSE-C 代替时间对齐量的解释。未测得 I 或 AT 的语音口型同步方向。

| 核验对象 | 口径与观察 |
|---|---|
| SyncNet 论文 §2–4 | 五帧 25 Hz 口区灰度图与 13×20 MFCC 配对，名义 200 ms。256 维嵌入间取欧氏距离，§4.1 的论文搜索范围为 ±1 s，并跨窗平均。训练负对由同一电视讲话片段的音频随机平移至多 2 s 构成。保留片段的人眼评价没有精确真偏移标签。[原论文](https://www.robots.ox.ac.uk/~vgg/publications/2016/Chung16a/chung16a.pdf) |
| 作者发布的 SyncNet 源码 | 人脸轨道为 224×224，音频 16 kHz 单声道。评估以每帧 640 个采样点建立时基，每个视觉窗读 5 帧，音频窗读 20 个 MFCC 步，每帧起点移动 4 步。公开模型为三通道、默认 1024 维嵌入。两篇论文的数字和当前公开代码分别绑定。[前处理](https://github.com/joonson/syncnet_python/blob/907c0b579c2e2d83f0eae1b2ac9e720cde4e5623/run_pipeline.py#L241-L245) · [模型](https://github.com/joonson/syncnet_python/blob/907c0b579c2e2d83f0eae1b2ac9e720cde4e5623/SyncNetModel.py#L40-L54) · [评分](https://github.com/joonson/syncnet_python/blob/907c0b579c2e2d83f0eae1b2ac9e720cde4e5623/SyncNetInstance.py#L93-L145) |
| Wav2Lip 原论文 §3、§4 | 训练使用 LRS2 上的彩色下半脸专家与余弦相似度。评估使用预训练 SyncNet，在 LRW、LRS2、LRS3 和 ReSyncED 上报告同步指标。表 1 三个标准测试集的视觉 GAN 版均有更低 FID，同时 LSE-D 升高、LSE-C 降低。该得失属于作者的真人说话视频域。[原论文](https://arxiv.org/pdf/2008.10010v1) · [作者评估说明](https://github.com/Rudrabha/Wav2Lip/blob/bac9a81e63ecc153202353372e5724b83d9e6322/evaluation/README.md#L3-L25) |
| 发布的偏移与汇报口径 | 公开 SyncNet 和 Wav2Lip 的评分入口都默认扫描 31 个偏移候选，范围 ±15 个 25 fps 步，即 ±600 ms。Wav2Lip 的 MP4 直读入口没有在抽帧时强制转换帧率，真人视频入口另调用 25 fps 前处理。LRS 入口按视频汇报平均 D 和 C，真人视频入口逐脸轨汇报 D 和 C，两者均省略带符号偏移。[SyncNet 入口](https://github.com/joonson/syncnet_python/blob/907c0b579c2e2d83f0eae1b2ac9e720cde4e5623/run_syncnet.py#L10-L13) · [Wav2Lip LRS 入口](https://github.com/Rudrabha/Wav2Lip/blob/bac9a81e63ecc153202353372e5724b83d9e6322/evaluation/scores_LSE/calculate_scores_LRS.py#L13-L44) · [真人视频入口](https://github.com/Rudrabha/Wav2Lip/blob/bac9a81e63ecc153202353372e5724b83d9e6322/evaluation/scores_LSE/calculate_scores_real_videos.py#L8-L33) |

设搜索半径为 s，候选 j 比较视觉嵌入 V[i] 与音频嵌入 A[i+j−s]。代码把音频嵌入两端补零，对每个候选计算平均距离 d[j]，返回 offset=s−argmin(d)、D=min(d)、C=median(d)−D。因此在正确匹配可识别时，口型相对固定音频晚 k 个评估步对应 +k，音频晚 k 步对应 −k。给 31 项距离中的一项赋 2、其余赋 10，把最低值放在索引 20、15、10，得到 −200、0、+200 ms，三者 D=2、C=8。这是分数定义的反例，适用范围限于距离汇总的可识别性。[评分器实现](https://github.com/Rudrabha/Wav2Lip/blob/bac9a81e63ecc153202353372e5724b83d9e6322/evaluation/scores_LSE/SyncNetInstance_calc_scores.py#L119-L136)

本地口径是 15 fps、60 个唯一提交帧和 51 个表情系数，5 个原始帧的名义窗口约 333 ms。已有系数代价保留抖动与幅度变化，无法给出相对原音轨的口型时移。需要同源音轨、系数到可比口区图像的映射，以及经核验的音画时间原点与统一支持。作者指标的读数范围和经验阈值没有在本地渲染域得到验证。[本地时间口径](../../utils/c010_arm_screen_metrics.py#L231) · [系数定义](../../utils/deployment_contract.py#L21)

未来的单项校准固定参考片段、音频、脸部绑定、相机、裁剪、时基和评分设置。对口颌序列施加 0、−3、+3 个原始帧的平移，在对应事件支持上保持原振幅，禁止循环回卷。另在零时移下围绕同一中性参考施加 0.75 和 1.25 倍增益，核验没有裁切。全部条件使用共同有效窗口。预期两个纯时移条件相对基准分别读出 −5、+5 个 25 fps 步，误差各不超过 1 步，纯增益条件的相对偏移各不超过 1 步。另报 D 和 C 的变化。参考谷底不唯一、触及搜索边界或输入失效则保留未知，判据限于该观测路径。若改为排除零填充的共同支持汇总，须与原发布口径分开注明。校准尚未执行。

讨论 v5 全部代价、I/AT 的 REGRESSION_STOP、自然度、双腕与语音协调、原 neural 最终 RNG/flags 均沿用既有证据状态。本轮未测得模型收益或退化。研究主机、训练、推理、评分、样本和权重传输均为零。

唯一下一步为 C010_MOUTH_SYNC_TIMESTAMP_MAPPING_AUDIT。核对 15 Hz 提交帧到 25 Hz 呈现时间及原音轨样点的映射，定位两路时间原点是否能由现有合法源码和发布字段核实。

[逐项来源](../../logs/c010_speech_mouth_sync_primary_transfer_audit_JSON_20261112_v1/speech_mouth_sync_primary_transfer_audit.csv) · [公式、反例及校准判据](../../logs/c010_speech_mouth_sync_primary_transfer_audit_JSON_20261112_v1/iat_speech_mouth_sync_primary_transfer_audit.json) · [唯一下一步](../../logs/c010_speech_mouth_sync_primary_transfer_audit_JSON_20261112_v1/next_single_unit.json)
