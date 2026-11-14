# C-010 结果与讨论 v95：实数可逆与 native 浮点条件信息

2026-11-09。完成 ONE_NATIVE_ENDPOINT_REAL_INFORMATION_VERSUS_FINITE_PRECISION_SCREEN，接续 [v94](2026-11-09-c010-results-discussion-draft-v94.md)。[证据入口](../../logs/c010_native_endpoint_finite_precision_information_JSON_20261109_v1/final_state.json)、[来源绑定](../../logs/c010_native_endpoint_finite_precision_information_JSON_20261109_v1/input_bindings.json)、[源码范围](../../logs/c010_native_endpoint_finite_precision_information_JSON_20261109_v1/source_certificate.json)。本轮为冻结源、官方数值说明和手工 binary 推导；没有浮点实验、模型、AD、数组、远端或新增预算。

## 本轮结论与减少的不确定性

**实数 endpoint map 单射不能认证 native 数值映射保信息；小增益也不能单独证明丢信息。** 给出最终舍入造成的别名（精确 field/time，FMA亦不能消除）、上游 field 舍入造成的别名（末减法完全精确仍不能恢复），以及保信息的幂二缩放/native 正例。推出有限输入支撑上的分离充分条件，区分绝对逆增益、相对误差与条件数。实际 E9 的 dtype、指令融合、条件碰撞和动作影响仍全未知；不将位级差异当作 G 目标或动作退化。

## 1. 源码证明到哪里

冻结 transformer795–809 的顺序为 (timesteps/1000).to(expression.dtype)、broadcast、expression-t*exp_noise_t、detach、known where、与 audio concat 后交 G。这里显式 cast 的是 t；没有为 exp_noise_t、乘积或结果独立指定 dtype，也没有显式 FMA intrinsic。仅凭表达式不能认证实际公共 dtype、kernel 融合/编译、autocast 或全局 default。detach 是 AD 边界，不修复舍入。

flow_matching110–134 的 train t 创建无显式 dtype，传入1000t，外部 endpoint 用原 t；sample178–198/250–267 的 linspace/full 同样未在这些行显式指定 dtype。prefix59–89 将 provided gt 转成 template dtype 后恢复 known。因而下面只分析 free C；不能据此说 known C 带有同一重构误差。未复做 v77 的时间回传 law 或 v75 的 rollout Jacobian。

[NVIDIA CUDA12.0 官方说明](https://docs.nvidia.com/cuda/archive/12.0.0/floating-point/index.html)区分两次舍入与一次 FMA 舍入，并说明融合/次正规数处理受实现选项影响。[PyTorch2.15 数值说明](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html)不保证数学等价表达式或跨版本/平台逐 bit 一致。这两份仅用于限定参考算术模型，未认证实际安装版本或原 neural 最终 flags。未下载原始网页，引用范围记录不冒充原页 SHA。

## 2. 显式误差预算，不从 cancellation 自动推断损失

固定 0<t<1、producer/context。参考 C=e-t f，送入算术的存储量为 e_bar=e+de、s_bar=t+dt、f_bar=f+df。df 可以包含上游场近似/舍入与输入变化，不只末乘法误差。令

    c0=e_bar-s_bar f_bar,
    B0=|de|+t|df|+|f||dt|+|dt||df|,
    |c0-C|≤B0.

仅对指定 binary p、u=2^-p、nearest-even、所有操作有限 normal 或 exact0、无 overflow/underflow/FTZ/混合 cast 的参考实现，两次舍入 p_bar=RN(s_bar f_bar)、c_bar=RN(e_bar-p_bar) 满足

    |c_bar-C|≤B0+u|s_bar f_bar|+u|e_bar-p_bar|
             ≤B0+u|c0|+u(1+u)|s_bar f_bar|.

若实际执行一次 FMA RN(e_bar-s_bar f_bar)，则界为 B0+u|c0|。FMA 可去掉独立 product-round 项，但不能恢复已经丢掉的 field/input 信息或取消最终输出量化。这不是建议改写 FMA 或更高精度。

近抵消会使 |C| 相对 |t f| 小，暴露上游/乘积误差，令相对 endpoint 误差放大；但两个近邻存储数的减法也可能精确。不能把 cancellation 等同“减法必然新造大绝对误差”。上式只是上界；大上界不证明实际误差大、碰撞或动作受损。实际算术不符合假设时不能硬套此界。

## 3. 最终舍入反例：实数可逆，精确 field/time，仍有别名

指定 p≥3、u=2^-p，指数范围充分，无 underflow。固定 t=1/2，严格单射 C*(e)=1+(e-1)/4=3/4+e/4。它正好是 v94 ideal Gaussian posterior map：ell=t=1/2、mu=6/7、tau_E²=1/7 时 q_E=2/7、kappa=1/4、截距3/4。此为理想 marginal FM 参考，非实际 E9。

两个不同可表示输入 e1=1、e2=1+2u；精确 field 为 f1=0、f2=3u，t f2=3u/2 也可精确表示。实数 endpoint 分别1和1+u/2。1以上的浮点间距为2u，两者严格位于输出1的舍入单元内，所以最终 native RN(e-t f) 都为1。这里没有时间/场/乘积误差，FMA 也给同一别名；问题发生在最后一次舍入。

这证明“实数可逆→数值可逆”不成立，却不是概率风险结论：连续 Gaussian law 的两个孤立点是零测集，不能直接声称原九项风险已严格变坏。要联系 G，必须明确输入量化产生的正概率事件，并证明给定完整 G/A 后它们仍有不同 G 相关 target law。实际 E9 碰撞未测。

## 4. 上游 field 舍入反例：末减法精确也不能补回

仍用 e1/e2、t=1/2。取 kappa=2^(-(p+2))=u/4>0，严格单射 C*(e)=kappa e，精确场 f*=2(1-kappa)e。它也可嵌入 mu0、tau_E²=kappa/(2-kappa) 的理想 Gaussian reference。假设 toy producer 交付 nearest p-float 场：e1 的 f*=2-u/2 舍入为2；e2 的 f*=2+(7/2)u-u² 舍入为2+4u。故两点的交付场都恰为2e；t f_bar=e、末减法完全精确地得到0。FMA亦为0，且无需输出 underflow。

这里丢失发生在交付场的舍入，后续精确运算无法恢复；不等于实际神经网络采用这个 toy producer 或已进入此增益区间。未实算任何 p/FP32 示例。

## 5. 保信息正例、分离证书与逆增益

直接映射 C(e)=2^-m e，在有限存储浮点集合上只要缩放后仍在 normal/in-range，幂二指数缩放可以精确且单射；可表示的小增益不必降低相对信息。它不是 native 替换提案。native 正例 t=1/2、精确交付 f=e，使 e-RN(t f)=e/2 完全精确。进一步，1≤m≤p、kappa=2^-m、有限输入 e=2^q 且范围充分时，精确交付 f=2(1-kappa)e，乘积/末差均可表示，native 仍精确保留不同2次幂。此正例有输入支撑/field 精确条件，不覆盖任意 E9。

比较同一有限存储输入支撑（不是拿所有实数和有限 format 比），若对所有 e1≠e2 有

    ||H(e1)-H(e2)|| > b(e1)+b(e2),
    ||c_bar(e)-H(e)|| ≤ b(e),

则三角不等式保证数值输出不碰撞。对 H=beta+kappa e、最小输入间距 d_min、统一误差界 epsilon，kappa d_min>2epsilon 是充分条件；失败不等于必然碰撞，具体 output-bin alignment 重要。实际 E9 没有这项证书，也没有正碰撞证据。

精确 affine 逆把绝对 endpoint 不确定性 epsilon 放大为 epsilon/kappa。标量线性 condition number 仍是1；affine 相对敏感度还与偏移/输入输出尺度有关。beta=0 且舍入误差随 |C| 缩放时，相对逆误差仍可为 O(u)，不能仅凭1/kappa大宣称丢 bit。offset 主导或上游绝对误差则是不同情形。

## 6. 收益、退化、原九项与成本

本轮将“低t或高t/小gain会丢信息”的粗断言变成可区分的机制：最终量化、上游 field 误差、输出 offset/间距、动态范围与精确缩放。它们可能改变 E→G 条件，却没有 response 符号、时间抖动、缩幅、表情退化或协调的实际因果证据。位级差异若只涉及 G 无关变量，可完全不影响目标；同样低 jerk/loss 不认证联合改善。

完整原九项保持：FM1000，G velocity1000/tail250/acceleration500/jerk100，E velocity1000/acceleration500/jerk100，semantic Huber100；192分母、mask/known U/SO(3)、原50步RK4均未变。精度/FMA改写可能改变训练条件分布、调用/带宽/显存/时延及输出，不能当免费修复；本轮无准入、无代码/默认推理改动。未来还需全部姿态、幅度、表情、自然度、协调及参数/调用/BN/RNG/EMA、RSS/显存/FLOPs/IO/时延、准备/传输代价。

I/AT各755更新、v5退化1115/1039/1268、六比较17340 costs/30 cores全部REGRESSION_STOP、H_P_DEFICIT_ONLY=false 保持。质量仍为姿态/幅度/表情/自然度NOT_MEASURED，协调NOT_ESTABLISHED，实际E9响应UNKNOWN。原neural最终RNG/flags、IO11/observer、旧32MiB/180s及helper身份未知、v79真实Python/helper退出/资源、v83超时STOP/身份/RSS/IO、v92末stage r/h/组装质量、v93 score校准、v94信息充分性/恢复稳定性均保留；新数值条件不解除旧未知计数。v79/v83不补plan/patch/重试/v2/regrant，无准备队列。

517条历史绑定与18条本轮来源绑定逐字节SHA核验，重复不去重；未读取封存载荷。模型/数组/前向/AD/更新/模拟/远端均0，研究计算/实验准备/LAN传输各0秒。本地源/官方HTML读取、手工推导、文档哈希工作非零，整轮墙钟未完整计量，未激活旧余额或新预算。文档验证成功不是动作质量证据。

## 唯一下一

**ONE_QUANTIZED_E_ALIAS_ORIGINAL9_TARGET_RISK_REVIEW**：一次固定正t的源码/手工概率风险审查，把本轮有限浮点别名嵌入明确的 input-rounding channel，保留完整 G/A 和原九项，证明或否定正概率且 G相关的风险损失，并给无关别名反例。量化 E-bin 的后验一般非 Gaussian，不能沿用 Gaussian center 自动最小化 Huber 或用 FM均值替代原九项最优。不重复 v94 连续 e²折叠或 v75/v77，不做模型/数组/FP32实测/模拟/AD/远端/实现/训练/新预算，不续旧准备。
