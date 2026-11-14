# C-010 结果与讨论 v58：语音事件时钟不能免费保幅减抖

2026-11-09，完成[v57](2026-11-09-c010-results-discussion-draft-v57.md)冻结的最多三原始方法发现与一次筛查。**找到新的具体对象：Rhythmic Gesticulator的语音事件时钟规范化；但直接套用旧FM输出不准入。即使连续姿态路径与端点完全相同，平滑、严格单调的物理时间变换也能改变原full60帧对RMS幅度，并使原段内零jerk变为非零。** 这是否定“免费保幅减抖”的全称保证，不是当前实际动作退化观测，更不是否认该论文的原生节奏收益。

本轮只读原文、官方源码文字与已绑定书面定义，人工解析；无数组、模型/权重、GT、生成、风险/物理评分、梯度、训练、远端或新预算。保持I/AT负结果、讨论v5、全部收益/退化/STOP/claim和未知。

## 三个发现对象及去留

| 原始方法 | 实际机制与本轮去留 |
|---|---|
| [Rhythmic Gesticulator，2210.01448v3](https://arxiv.org/html/2210.01448v3)，§4.2、6、7 | 从音频onset及伪节拍切片，训练时缩放到统一时长，生成后恢复原时长。选作本轮完整筛查；原生去掉beat canonicalization的比较支持其整套方案，但不是对同一旧FM轨迹只改时钟的对照。 |
| [DuoGesture，2605.26236v3](https://arxiv.org/html/2605.26236v3)，§3–4 | 语义/节拍双流及语义门控、质量分数加权的rot6d二阶差分正则。保留新候选的原生正证据，也保留uniform prior回退；它不是物理相位重定时。当前直接移植不准入。 |
| [LivelySpeaker，2309.09294v1](https://arxiv.org/html/2309.09294v1)，§3、4 | 给语义输出加噪，再用新训练的audio diffusion prior去噪。不是保持轨迹内容不变的纯节拍校正；需要另一模型与额外采样，不能免费套用当前FM。它自己也提醒beat分数会被密集异常运动抬高。 |

精确标题及事件时钟/retiming关键词排重未定位本轮这项完成分析。旧音频格点偏移、窗口曝光相位、mask中继、固定噪声/增益、平滑/导数loss仍是已消费路线；没有因新名字重开。旧Gaussian bridge中的IBP是integration by parts，不与DuoGesture的Inertial Beat Prior混淆。[发现与排重](../../logs/c010_speech_event_phase_primary_JSON_20261109_v1/primary_discovery_and_dedup.json)。三篇均读HTML，原论文字节SHA保持NOT_CAPTURED_HTML_WEB_READ。

## 官方简化版同时改了什么

从作者[项目页](https://pku-mocca.github.io/Rhythmic-Gesticulator-Page/)进入官方仓库，固定[提交aa35bca9b736985e156658670d23619d193cf68d](https://github.com/Aubrey-ao/HumanBehaviorAnimation/tree/aa35bca9b736985e156658670d23619d193cf68d)。仅取九份必要源码/配置/README，全部Git blob字节身份通过。初次五份无尾LF源码副本被本地保存工具加了LF，原副本及失败清单保留；仅新增去掉该单个LF且匹配官方blob的新副本，不覆盖旧记录。[精确字节清单](../../logs/c010_speech_event_phase_primary_JSON_20261109_v1/exact_source_byte_manifest.json)。

以下路径相对官方的HumanBehaviorAnimation/RhythmicGesticulator/Simplified_Version：

| 源码位置 | 静态事实 |
|---|---|
| Data_Preprocessing/Utils/audio_features.py:79–162 | onset检测输入为音频与范围；不读取未来motion target决定onset。 |
| Data_Preprocessing/Utils/beat_features.py:80–123 | 首段和后续段的tick规则不同；后续段保留前边界作插值，再去重复帧。训练时motion和audio一起变时钟。 |
| Data_Preprocessing/Utils/utils.py:75–126 | position线性插值，rotation用Slerp再转Euler。没有因此得到全轨迹C2/C3保证。 |
| generate.py:187–213 | 按原scope恢复tick并去重复边界。 |
| [generate.py:215–217](https://github.com/Aubrey-ao/HumanBehaviorAnimation/blob/aa35bca9b736985e156658670d23619d193cf68d/HumanBehaviorAnimation/RhythmicGesticulator/Simplified_Version/generate.py#L215) | 恢复时长后，cv.getGaussianKernel(5,1)与cv.filter2D还处理一次Euler/position通道矩阵。它是额外滤波，不是时钟恢复的恒等操作。 |
| README:176–182、Trinity配置 | 明称simplified：autoencoder+kmeans、删text/silent hint/style code；配置20fps、uniform_len10、onset .2–.5秒，pos_enc关闭。 |

因此不能将简化源码、论文全模型和某次原生结果权重当成同一对象。**额外滤波只是在该固定公开简化版里被核实，不能倒推原论文报告分数也用了它。** 原生训练还涉及新的词元/特征/解释器和重算time-stretched音频特征，并非给旧输出贴节拍标签即可获得同等能力。[源码/原生证书](../../logs/c010_speech_event_phase_primary_JSON_20261109_v1/rhythmic_native_and_code_certificate.json)。

Rhythmic原生Trinity比较中，去canonicalization的FGD/PMB为16.13/78.18，完整方案为10.78/91.36；正证据保留。其audio-only版本弱于完整输入，onset范围变化也可能使节奏与分布指标走向不同。上述均为作者报告，未复现，不认证当前E51/G141、局部幅度或全部代价。

## 一个原full60幅度与段内jerk的解析反例

这是本轮人工推导，没有创建60帧数组、运行数值toy或读取旧动作。原幅度定义与物理差分按[v30](2026-11-09-c010-results-discussion-draft-v30.md)、[v31](2026-11-09-c010-results-discussion-draft-v31.md)及其原源码身份引用。原A包含全部n²有序帧对及自身零距离，**不是除以无序帧对数**。

固定单位轴e、0<a<π、时长T>0，原连续姿态路径为R(s)=Exp(a s[e]×)，s∈[0,1]。取0<ε<1，定义物理时间变换：

```text
h(u) = u(1−u)(u−1/2)
φ(u) = u + εh(u)
R̃(t) = Exp(a φ(t/T)[e]×)
```

h'(u)=−3u²+3u−1/2，故φ'(u)≥1−ε/2>0；φ(0)=0、φ(1)=1。两条运动具有**相同端点、相同有序连续姿态路径和相同几何范围**。但均匀物理时间的驻留权重变了，固定帧格点采到的多重集也一般不同。

对原60帧令u_i=i/59。反射对称使mean(h_i)=0、mean(u_i)=1/2，且：

```text
Cov_pop(u,h) = (1/60) Σ_i (u_i−1/2)² u_i(1−u_i) > 0
Var_pop(φ) = Var_pop(u) + 2ε Cov_pop(u,h) + ε² Var_pop(h)
           > Var_pop(u)
```

同轴且总角度小于π，任意帧对主支SO(3)距离恰为a|φ_i−φ_j|。复制到任一原关节组，原关节归约不变，因此原定义精确给出：

```text
A_full60² = (a²/60²) Σ_(i,j)(φ_i−φ_j)²
          = 2a² Var_pop(φ)
```

于是full60幅度严格增加。只需这一支持变了，就足以反驳“原full及六个局部支持幅度全部保持”；没有断言每个局部块必朝同一方向变化。它也不等于相对GT误差必变坏：原本欠幅时增幅可能有益，原本过幅时可能有害，实际必须保留同例有符号与绝对误差。

原轨迹的同轴body角速度为常量。新轨迹的角速度为(a/T)φ'(t/T)e；角jerk为：

```text
d²ω/dt² = −6aε e / T³ ≠ 0
```

在均匀60帧上，原producer的相邻body log后再两次差分，恰为这个三次角度多项式的三阶差分，除以Δt³后同样是−6aε/T³。原轨迹为0，新轨迹在有效段内模板中非零；没有借主支切口、被排除交接或插值误差制造差别。

结论 **H_FREE_RETIME=false**。和v31的块内置换反例不同：旧置换保持每个支持的姿态多重集，所以幅度不变；此处顺序严格单调、连续路径相同，却改变均匀时钟的采样驻留，所以幅度会变。不能以旧置换不变性推出时间缩放不变性。[解析证书](../../logs/c010_speech_event_phase_primary_JSON_20261109_v1/retiming_amplitude_jerk_analytic_certificate.json)。

## 从规范时钟回到物理帧的全部代价

对规范时长L恢复到d的仿射块，α=L/d，块内导数按α、α²、α³缩放；不是只将pose放回原时间戳而导数保持。邻块α不同，即使pose连续也不保证速度/加速度连续。一般光滑曲线的时间复合还出现φ''、φ'''项；本轮SO(3)证明限于同轴族，不将欧氏链式公式直接套给任意三维body分量。

这给出必要但尚未准入的识别结构：若以后有独立证据支持事件估计器，在**同一人/内容/noise/权重/源轨迹**下，比较identity-map且经过同样重采样流程的sham与事件map，所有指标回到原物理FPS；若再声称效果来自真实语音事件而非一般clock deformation，还需预先约束间隔与变形强度/边界算子匹配的事件sham。随便随机平移事件并不保证φ导数成本相同。

同时warp E/G可能移动唇形相对原音频的时刻；只warp G又可能改变E/G相对时序。两者均不能用“用了同一语音”认证协调。onset及伪节拍不等于真实必须发生的gesture事件，未来GT动作事件不能充当推理输入。人物/情绪曝光也须固定，不能从音量或文件名补动作幅度/情绪。

**这只是可证伪对照结构，没有样本数、更新步数、时间资源或完整runner，不是可执行合同。** 当前不建立重定时/滤波/新VQ或特征接口准备队列；没有更改默认推理。[识别与准入](../../logs/c010_speech_event_phase_primary_JSON_20261109_v1/identifying_contrast_and_admission.json)。

## DuoGesture留下的独立问题

它的“inertial”模块实际惩罚decoded rot6d二阶差分，按质量、语义门及posterior variance加权；face不受该项约束。它不是已验证的刚体惯量/力矩方程，当前来源也没有认证其stop-gradient、归约和部署情绪标签来源。

保留Table3的原生结果：无IBP、uniform、DeLeva的relative LDLJ依次−.4904、+1.2790、−.0390，FGD依次4.178、4.278、4.081。**uniform比无prior更差，而DeLeva包改善**，不能合并成“平滑均有效”。原生完整模型的部分面部量也并非全面支配。上述不等于当前自然度/协调已测。

唯一下一单元：**对这个native“DeLeva优于uniform”的解剖学解释作一次loss dose、有效支持与学习门控的可识别性审查。** 若官方补充/源码可得，只读取有关部分，明确归一化/关节集合/dt、解码梯度和Ψ/variance的detach；提出dose匹配及关节分配sham，或明确不能单独定责。保留其完整包的原生正证据，不先把它抄成当前九项之外的新loss，不新建训练/准备队列。[冻结下一单元](../../logs/c010_speech_event_phase_primary_JSON_20261109_v1/next_single_unit.json)。

本轮减少了：事件时钟是否有推理可得实现（有音频驱动实现）、原生方案是否只是纯时钟（否）、路径相同是否认证原幅度与jerk（否）三个未知。当前主要根因、实际时序纠错收益和联合合格方案仍未确定。

I/AT各755更新，三比较1115/1039/1268回退、六比较17340成本/30核心及全部STOP保持；H_P_DEFICIT_ONLY=false。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags及IO11/observer UNKNOWN、32MiB/原连续180s NOT_CERTIFIED、helper创建身份NOT_RECORDED；v41/v45准备STOP及退役helper身份保留。研究与远端传输均0，本地文献/文档墙钟单列，旧余额不变成预算。[发布入口](../../logs/c010_speech_event_phase_primary_JSON_20261109_v1/final_state.json)。
