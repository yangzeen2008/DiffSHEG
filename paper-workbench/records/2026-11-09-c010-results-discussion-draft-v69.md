# C-010 结果与讨论 v69：PCEN/LEAF有原生声学正证据，但不是同窗、严格增益不变、零代价的动作修复

2026-11-09，完成[v68](2026-11-09-c010-results-discussion-draft-v68.md)冻结的两原始方法审查。**保留原生声学收益及回退；H_FREE_SAME_WINDOW_EXACT_GAIN_INVARIANCE=false。** PCEN的平滑状态、正ε、归一化指数及输入下限都影响结果；LEAF还改变滤波/池化/原波形访问。它们不能直接替换当前条件并宣称同信息、无额外历史或已改善动作。

筛选结论：保留“同一可见Mel上的、明示重置状态的固定PCEN表示”作为待辨别假说；直接LEAF替换、连续EMA状态免费移植及仅凭声学分数开启训练均不准入。本轮没有实施候选或启动实验。

## 原文与官方源码身份

实际阅读版本为[PCEN arXiv:1607.05666v1](https://arxiv.org/pdf/1607.05666v1)（2016-07-19，5页）和[LEAF arXiv:2101.08596v1](https://arxiv.org/pdf/2101.08596v1)（2021-01-21，16页，文内标为ICLR 2021）。PCEN作者页另给出[ICASSP 2017书目信息](https://getreuer.info/papers/wang2017trainable/index.html)，不把书目年份当成另一PDF内容核验。OpenReview入口出现浏览器校验，未重试，改读公开arXiv原文。两PDF字节SHA及下载来源均固定在[来源清单](../../logs/c010_audio_frontend_primary_screen_JSON_20261109_v1/primary_source_manifest.json)。

官方google-research/leaf-audio固定提交[b130481b7ddeffceaa265eba4e49a49ed7352d7e](https://github.com/google-research/leaf-audio/commit/b130481b7ddeffceaa265eba4e49a49ed7352d7e)，提交时间2022-03-01。只取frontend、postprocessing、impulse_responses、initializers四个源码文件文字，逐个用固定Git树核对Git blob SHA1并另存SHA256；未import TensorFlow、安装库或读权重。**2022源码不补成2021论文原跑版本证书。** [源码身份](../../logs/c010_audio_frontend_primary_screen_JSON_20261109_v1/official_source_identity.json)。

使用PDF技能及本机Poppler阅读源论文页图，核对LEAF印刷页7、8表1–4和PCEN第4页图4/5，另看公式相关页面。网页截图接口没有返回可见图像，实际视觉核验来自本地PDF渲染；这些只是文献阅读图，不是动作/特征数值实验。

## 原生正负证据，均为作者报告而非复现

| 原文位置 | 收益与限制 |
|---|---|
| PCEN §4.2–4.4、图3/4 | 困难车内远场在0.1 FA/h处报告相对其多响度log-mel基线约14个百分点FR绝对下降；学习版在所列远场及近场曲线有收益。训练依赖多响度数据和bootstrap；多平滑器增加计算，交替单平滑器是另一个降成本配置。 |
| LEAF表1/2 | 单任务平均73.9→76.9%；但Mel-PCEN 76.4、Mel-sPCEN 76.0，学习平滑并非每种配置都更好。声景99.2→99.1是点估计回退，不能据此宣布显著退化。 |
| LEAF表3/4 | 多任务平均77.8→79.3%；乐器70.7→70.2有点估计回退。AudioSet列LEAF前端448参数；小参数量不等于无卷积、梯度或IO成本。 |

指标、置信区间语义与任务范围按各原文保留；上述声学分类/检出结果不证明表情轨迹、动作强度、协调或自然度，也不是本项目等代价比较。[PCEN原文](https://arxiv.org/pdf/1607.05666v1)、[LEAF原文](https://arxiv.org/pdf/2101.08596v1)。更多native数值不从曲线人工插值。

## 静态源码给出的实际机制

[postprocessing.py固定版](https://github.com/google-research/leaf-audio/blob/b130481b7ddeffceaa265eba4e49a49ed7352d7e/leaf_audio/postprocessing.py)使用逐通道EMA、floor、root及参数约束；每次call以输入首帧作为initial_state。root是压缩指数的倒数，不能把root=2误当成论文式中的指数r=2。该类默认floor=1e−6；[Leaf构造器](https://github.com/google-research/leaf-audio/blob/b130481b7ddeffceaa265eba4e49a49ed7352d7e/leaf_audio/frontend.py)传入floor=1e−12、alpha=0.96、smooth_coef=0.04，并允许学习平滑；其call在压缩前还执行max(pool_output,1e−5)。滤波/池化用SAME padding，默认25ms、10ms步长。这些均是固定源码事实，不是原论文每个实验的实参认证。

固定代码的双下限抑制低能量奇异行为，也使输入缩放不再是全流程的严格齐次变换。前置max在其一般非负输入域上有多对一映射；不能把带它的整个前端未经证明称为可逆。反过来，**归一化这个名称也不足以证明未裁剪PCEN一定丢掉绝对能量信息**：完整序列、初始化、ε和参数域会影响可逆性，本轮不替它补结论。

## 本轮推导：增益和窗状态是两个独立条件

下面是对上述公式的手工分析，不是作者实验复现。用E表示输入能量，H表示EMA状态，避免与本项目原Mel的M混名：

```text
H_t = (1−s)H_(t−1) + sE_t
P_t = (E_t/(ε+H_t)^a + δ)^r − δ^r
```

即使整体增益g>0、且入口状态也同倍缩放，使H'_t=gH_t，归一化输入仍为：

```text
gE/(ε+gH)^a = g^(1−a) E/(ε/g+H)^a
```

只有在ε=0、a=1、H>0且状态同倍缩放等限定下，这一层才严格消去常数g；固定正ε或a≠1通常留下尺度效应，后续单调压缩不会自动令不同输入相同。若前面还有max能量下限，连H'=gH的前提也未必成立。不能把原生抗响度收益升级成全参数/全能量域精确不变性。

再固定同一后续E、相同s，两个历史入口状态不同，则经过k步：

```text
ΔH_(u+k) = (1−s)^k ΔH_u
```

0<s<1时，任意有限k通常不使非零差精确消失。每窗首帧初始化与整录制连续EMA因而不是同一合同；同一共享Mel可得到不同压缩特征。连续状态虽是因果的，仍使用更早音频，不能同时宣称只见当前34帧。warm-up可做近似，但需要误差界和数据范围，不能声称有限热身后逐值相同。

时间常数也必须按物理步长解释：τ=−Δt/log(1−s)。原方法10ms的s直接搬到15fps时，τ按步长比20/3放大；保持τ须用s_new=1−(1−s_old)^(20/3)。这只是时间尺度换算，不是建议实参，更不认证当前128bin/34帧输入与原生声学前端匹配。[增益/状态证书](../../logs/c010_audio_frontend_primary_screen_JSON_20261109_v1/gain_state_aperture_certificate.json)。

## 对DiffSHEG的单一筛选判决

同窗重置、参数固定、只用原可见Mel的PCEN是确定性重表示，按v62不增加Bayes目标信息；有限网络学习收益仍可能存在，但需要容量、训练曝光和完整质量/成本对照。它不是原生连续EMA在当前工程中的同值重放。原M保留时也不能把新增分支的参数/梯度成本填0。

完整LEAF则重新处理波形、学习滤波和池化，当前缓存Mel并未被证明能重建这些输入/特征。当前C还含HuBERT，严格信息增量仍未证；但访问与时间/特征生产合同已经不同。不能用“drop-in”描述绕过来源、cache身份、时间轴、初始化、训练与全部代价门。其默认padding和未来卷积支持也不等于EMA部分的因果性。

因此直接移植关闭；**仅保留同窗固定PCEN的有限学习假说，不作实现/训练准入**。第一项需要澄清的科学问题是：未裁剪、已知重置状态和正ε下，完整PCEN序列是否可逆，以及增益压缩与能量可恢复性是否可以同时成立。若这项未辨明，就不能把前端称为“丢强度”或“无损稳定”。[判决](../../logs/c010_audio_frontend_primary_screen_JSON_20261109_v1/admission_and_unknowns.json)。

## 成本、旧状态与唯一下一

本轮新取两原文PDF、固定官方源码和元数据，源下载单独计时；PNG渲染仅服务文献阅读。0动作/训练特征载荷、权重、模型、AD、更新、远端计算，无准备/传输到研究主机、无新数值预算。文献指标只记AUTHOR_REPORTED_NOT_REPRODUCED，未计作本项目质量收益。

v63 STOP/候选/claim及旧余额保持，不续跑；I/AT各755、v5回退1115/1039/1268、六比较17340成本/30核心、H_P_DEFICIT_ONLY=false及全部旧收益/退化/SHA/raw null/unknown不改。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags与IO11/observer UNKNOWN、32MiB/原连续180秒NOT_CERTIFIED、旧helper创建身份NOT_RECORDED保持。

唯一下一为**ONE_RESET_PCEN_ENERGY_INVERTIBILITY_AND_GAIN_FRONTIER_SCREEN**：限定同窗完整序列、已知首帧重置、正ε及明确a/r/δ/s域，不含前置max裁剪，给出PCEN是否一一对应的证明/反例，并对照严格增益消除极限与能量恢复稳定性。只做一个闭合手工判决，原M/九项不改；不实现、读数组、启动模型或创建新预算。[下一单元](../../logs/c010_audio_frontend_primary_screen_JSON_20261109_v1/next_single_unit.json)。

本轮减少了原生证据、官方状态/下限行为及迁移信息范围的不确定性；真实FM主因、联合质量收益和完整代价仍未知。[证据与发布入口](../../logs/c010_audio_frontend_primary_screen_JSON_20261109_v1/final_state.json)。
