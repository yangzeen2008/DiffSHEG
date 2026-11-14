# C-010 结果与讨论 v101：采样梯度原始方法、截断语义与完整代价

2026-11-09。完成 ONE_SAMPLER_GRADIENT_PHYSICAL_OBJECTIVE_PRIMARY_SCREEN，接续[v100](2026-11-09-c010-results-discussion-draft-v100.md)。[证据入口](../../logs/c010_sampler_gradient_physical_objective_primary_JSON_20261109_v1/final_state.json)、[原文与版本](../../logs/c010_sampler_gradient_physical_objective_primary_JSON_20261109_v1/primary_method_screen.json)、[固定源码](../../logs/c010_sampler_gradient_physical_objective_primary_JSON_20261109_v1/official_source_manifest.json)、[梯度判决](../../logs/c010_sampler_gradient_physical_objective_primary_JSON_20261109_v1/gradient_provenance_review.json)。仅文献、源码和手工解析，未运行外部代码或研究计算。

## 本轮结论

**可微采样在方法层面成立，但“完整生成后评分”不等于“完整生成目标的总梯度”。低成本截断可能与完整目标梯度反向；所核验的 VADER 实验和官方 VideoCrafter 默认路径不能充当 native E9 全链物理方向证书。** 这减少了方法身份、导数来源、状态恢复和成本含义的不确定性，没有识别实际抖动/幅度失配的责任份额，没有动作改善或训练准入。

AlignProp [arXiv v5](https://arxiv.org/abs/2310.03739v5)已撤回，条目明确说明并入[VADER v1](https://arxiv.org/abs/2407.08737v1)。因此只读 DRaFT v2 与作者指定后继 VADER v1 两份原文；历史 AlignProp README仅作历史路由，未把它与当前代码混成同一实验。两PDF实际字节SHA、14个选定整页、9个官方固定blob均核验，详见收据。DRaFT专属官方实现未在本轮有界作者/论文链接中取得，不宣称其不存在，也不以第三方仓库补齐。

## 1. 原始方法证据及适用范围

| 原始来源 | 原生收益与限制，均非DiffSHEG结果 |
|---|---|
| [DRaFT v2](https://arxiv.org/abs/2309.17400v2)，PDF3–6、8、15、22–23页 | 全链反传与LoRA/checkpointing；K版停住截断边界，前向仍走完整链。小K的reward/计算折衷更好，长链梯度可爆炸；LV增加额外去噪和reward调用。图像reward提升伴随过优化、单样式坍缩和跨reward退化。原小/大规模约1.5h/4 TPUv4、8h/16 TPUv4；不是本项目预算或显存测量。 |
| [VADER v1](https://arxiv.org/abs/2407.08737v1)，PDF4–5、7、10–11、14页 | Alg1停早期prediction梯度；论文实验仅反传一个去噪步，随机解码部分帧。LoRA/fp16/checkpointing和长视频CPU图卸载换取成本。表1有原生reward收益，表2每比较100回答、fidelity79%/text-align61%；不是手势自然度/表情协调证据。论文报2张48GB A6000、平均12h，单16GB可支持；当前官方README却报4张A6000且另列单16GB配置，保留差异。 |

DRaFT图2/Alg1与VADER Alg1均需按实际reward最大化或loss最小化约定解释符号，不能仅照抄伪码中更新负号。这里没有据此指认作者实现错误。两文的图像/视频奖励、数据、基模型、DDIM/EDM与native RK4联合运动生成不同；提高原生reward不运输为姿态、幅度、表情、协调和全部代价的共同改善。

## 2. 官方固定源码的实际路径

VADER固定commit `c63a39ee370a7374814cd069989a144863fb6095`；历史AlignProp README固定commit `5e950b3f16ded622df15f4bea2eec93f88962f2b`。源码只下载为文本，按Git blob SHA及SHA-256验证，未import或执行。以下是代码层观察，不是该依赖环境的运行验收。

- `scripts/run_text2video_train.sh`：25 DDIM步、eta1、12帧、CFG12、batch1、累积8、decode_frame=-1。未覆盖parser默认backprop_mode=last。该配置仍做全前向；不能把只反传末步写成只做一轮denoiser。CFG在sampler里还含条件/无条件两次apply_model。
- `lvdm/models/samplers/ddim.py:173–191`：last令cutoff为steps−1，早期关所有参数requires_grad，后缀只开名字含lora者；rand随机cutoff、specific固定索引15。`save_on_cpu`包装p_sample；三个采样入口的no_grad被注释。它没有按论文伪码逐步调用stop_grad(pred)。在固定无梯度初态、冻结条件与仅LoRA参数前提下可形成后缀参数梯度；不据此普遍宣称它等价于任何带可训练条件/有梯度初态的图截断。
- `scripts/main/funcs.py:16–90`：-1随机选单帧，alt/all另有分支；`ddpm3d.py:557–565`的2DAE解码保留输入梯度，解码器自身冻结。只冻结权重不等于切断其输入Jacobian。CLI还广告fml，但此helper没有对应解码分支；actpred接受值在两处也不同。未执行该分支，记录静态接口不一致，不修外部代码。
- `train_t2v_lora.py:860–861`：每训练迭代用墙钟microsecond分别重设Python/Torch seed；952–962仅保存LoRA字典，启动first_epoch/global_step归零。已取得路径未保存完整optimizer/scheduler/RNG/flags的恢复快照。全仓未穷尽，不宣称所有平台均无恢复能力；此路径不足以通过本项目固定配对和恢复要求。

论文的one-step与这个默认路径相符，但论文GPU数与当前README的差异不能互相覆盖。LoRA减少可训练参数/优化器状态，不免费消除activation、decoder/reward反传、CPU卸载与往返IO。文献节省数据仅限其原生系统，不据此估本机/授权主机峰值或吞吐。

## 3. 手工反证：截断方向没有普遍的完整目标下降保证

此节为本轮自己的离散采样泛函分析，不是两论文原结论或native E9实验。对固定随机输入ξ，令x(n+1)=Φn(x(n),θ,ξ)，终点物理loss为L(x(N))。完整路径敏感度满足D(n+1)=A(n)D(n)+B(n)，其中A是状态Jacobian、B是直接参数偏导；总导数是∇L·D(N)。在边界m停梯度相当于把D(m)设零，丢掉从早期参数经状态传播来的项。若前向没有改变，得到的是“固定当前边界时后缀”的导数；不是原共享θ全采样映射总导数。不能仅凭有偏就断言实际方向总坏，也不能凭低方差推断与全目标同向。

取两步共享参数的手工标量反例：x1=−2θ，x0=x1+θ=−θ，L=(x0−1)^2/2。在θ=0，完整dL/dθ=+1，停住x1后的后缀导数=−1。后缀梯度下降令θ=η>0，真实L由1/2变成(1+η)^2/2，严格增大；全梯度下降在0<η<2下降。**所有值是纸面代数，没有数值运行。** 它只否证普遍同向保证，不具备native九项/SO(3)/数据分布，不能据此判E9截断必失败或重开旧路线。

若要称“当前默认采样值函数”的完整导数，还须明确native C.detach的AD导数与重跑前向数值导数差别，以及history、known-U、全部RK4 stage与最终组装。去掉no_grad只开图，保留C.detach也不会自动得到数值总导数；擅自删detach又改变训练导数约定。本轮不修改两者。

随机单帧可在均匀抽样、相同归一化等条件下估计可加逐帧reward的均值；这不直接覆盖需要相邻帧的速度/加速度/jerk、跨窗尾部或top-k。即使定义无偏帧tuple估计器，也还存在采样链梯度截断，且必须保护全部未抽帧质量。没有从“单帧reward”推导joint temporal loss的充分性。

## 4. Native迁移判决与全部质量代价

v100的观察缺口保持：桥上完整九项各层均值改善，I/AT完整生成门仍REGRESSION_STOP；不能归因只有FM掩盖或只有GT前缀。一个新的物理采样终点泛函原则上可针对该缺口，但必须先定义其真实物理目标及导数。原bridge的Z−Y不能搬到访问状态；原九项含field/FM语义，也不能自动改名为generated-motion reward。无新增teacher或任意reward权重。

当前**完整native全采样物理方向可获得且联合有益：UNKNOWN**；“直接移植低成本截断就有完整物理方向保证”：本轮手工反证否定其普遍版本。保留全路径研究可能，不据此开训或将该路线永久关闭。

原九项：FM1000；G velocity1000、tail250、acceleration500、jerk100；E velocity1000、acceleration500、jerk100；semantic Huber100。192分母、物理SO(3)/raw E、std、free-mask/known U与原50步RK4、后处理关闭状态不动。每窗200joint前向只是native调用基数，反传/重算和完整history多窗另算，未臆算内存/运行时。未来须逐一计条件/无条件call、全部stage、前后向/截断/checkpoint重算、历史/组装、参数/优化器/activation/显存/RSS、FLOPs/latency、卸载IO、BN/EMA/RNG/flags、副作用与停止恢复成本；准备、传输和研究计算分列。

原I/AT各755更新、v5退化1115/1039/1268，6比较17340成本/30core及全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false保留。合法旧pose/幅度/表情/world-hand代理实测没有被本轮NOT_MEASURED字段抹去；本轮没有新增动作测量，naturalnessNOT_MEASURED、coordinationNOT_ESTABLISHED、producer_authenticated=false和runtime_admissionNOT_EVALUATED继续保留。

全部旧未知原样继承：neural最终RNG/flags、IO11/observer、32MiB/180s/helper身份、v79退出/资源、v83超时STOP/身份/RSS/IO、v92实际r/h/组装质量、v93score、v94充分性、v95实际算术、v96相关风险、v97实际份额、v98SR、v99 joint-law及v100全梯度/资源未知。旧v79/v83没有patch/plan/retry/v2/regrant；AR1/弱核/三角/BN/prefix、旧反馈teacher和MotionCritic等未重开。原数据/权重/SHA/STOP/claim/未知计数均保留。

## 5. 完成证据、收益与唯一下一

本轮把“已识别原始方法”推进到“导数、默认实现、质量运输与资源边界已筛查”：发现撤回/后继路由，排除将VADER单步单帧实验当native完整物理梯度，给出截断可能反向的可证伪解析例，具体记录状态与论文/仓库成本差异。收益是收紧可研究方向；退化/局限是实际E9有效方向和全部质量仍未知，不支持任何联合改善声明。

668条继承绑定逐字节验证（保留重复），新输入与官方blob/PDF/14页渲染也绑定。模型/数组/AD/随机采样/训练/远端调用均0；研究计算、实验准备和LAN传输各0秒。互联网文献下载准备wall9.7671078秒（两下载可并发，单项9.7644559/4.8225771秒不可相加作wall）；渲染准备wall6.5721378999999995秒，以render_manifest收据为准。官方连接器获取与人工读图/分析/写回非零但未逐段完整计量，整轮wall未仪表化；不冒充研究计时或宣称总成本已量清。web PDF大小失败、一次编排变量TDZ错误及上下文输出截断均记录，未影响研究状态计数。未读封存输出，不提交/推送Git，不改默认推理，不启新预算或准备队列。

**唯一下一 ONE_NATIVE_ASSEMBLED_PHYSICAL_OBJECTIVE_GRADIENT_TARGET_SCREEN**：一次完整source/manual目标准入判决，追溯现有合法完整质量面板的物理量到最终组装值、配对参考/统计与原九项语义，区分可微loss、非光滑gate、分布量及缺失自然度/协调；明确什么方向命题可被现有证据检验、什么不可能由单样本reward保证，并作继续实现/不实现的完整判决。不得新增任意reward/teacher、删原九项、拆接口准备或复跑旧数值。此单元不是实验合同/训练准入，无模型/数组/AD/远端/新预算，active_run=false。
