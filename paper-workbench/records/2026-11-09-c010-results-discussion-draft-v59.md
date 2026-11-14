# C-010 结果与讨论 v59：DuoGesture 的质量权重、总强度与学习门控尚未分离

2026-11-09，完成[v58](2026-11-09-c010-results-discussion-draft-v58.md)冻结的Inertial Beat Prior（IBP）审查。**保留DuoGesture原生DeLeva完整方案优于所报告uniform/no-prior设置的证据；但当前可得原文/补充没有认证总权重归一化、关节分配sham和门控梯度，不能把收益单独定责为解剖学权重分配。** 新结果是精确的强度分解和条件梯度路径，不是新动作质量观测。

本轮无模型、数组、权重/GT、梯度执行、训练、评分或远端研究；没有新预算或实现准备队列。当前原九项、全部姿态/幅度/表情/协调及成本门保持。

## 新版本与源码访问边界

上轮明确读的是[2605.26236v3](https://arxiv.org/html/2605.26236v3)。本轮核验[版本历史](https://arxiv.org/abs/2605.26236)，发现最新为2026-10-31的[v4](https://arxiv.org/html/2605.26236v4)，其正文与S2/S3补充是本轮新增来源，不回写或冒称上轮已读。

v4补充说明64帧/30fps、4帧seed，IBP物理权重日程30–80 epoch、目标λ=.01、τ_base=.5、α=1，decoder在Stage2冻结。它仍未给出足以认证下列执行细节的材料：uniform标量是否配平、按权重和还是固定样本数归约、16维variance怎样成帧标量、精确joint-to-mass表、Ψ/variance是否detach、hard quantization前后的实际反传通路。这些逐项保持UNKNOWN，不由文字“frozen”“inertia”补全。

v4换到了可读的[官方项目页](https://duogesture.github.io/DuoGesture/)，其Code指向[匿名镜像](https://anonymous.4open.science/r/DuoGesture-E865/)。web读取无源码行；一次直接GET返回HTTP403。没有绕过、反复重试或执行外部代码。原ferdinandpaar项目地址不可读的记录也保留。本轮未取得代码SHA或论文原字节SHA，分别记UNKNOWN_NOT_READ和NOT_CAPTURED_HTML_WEB_READ；不影响完成下述独立解析审查。[版本与访问记录](../../logs/c010_inertial_beat_dose_gate_JSON_20261109_v1/primary_version_and_access.json)。

v4 TableIII与上轮v3数值一致：无IBP、uniform、DeLeva的FGD为4.178、4.278、4.081，relative LDLJ为−.4904、+1.2790、−.0390。**uniform的回退与DeLeva包的收益同时保留**，均为作者报告，未复现，不代替当前完整质量门。[原生收益/退化](../../logs/c010_inertial_beat_dose_gate_JSON_20261109_v1/native_gains_and_degradations.json)。

## 质量权重的精确分解

以下为人工符号推导，没有构造研究数组或执行toy。按原式，将有限有效joint/time支撑固定，记：

```text
q_j = sqrt(m_j/m_max) > 0
q̄ = (1/J) Σ_j q_j，r_j = q_j/q̄，mean_j(r_j)=1
c_jt = ||x_jt − 2x_j,t−1 + x_j,t−2||²
g_t = (1−Ψ_t)(1+α v_t)
```

v_t只代表一个已经明确给定的非负variance摘要；实际实现怎样从16维产生它尚未知。对相同g_t、支撑及固定非加权均值归约，β包含原scalar与日程，则：

```text
β E_(j,t)[q_j g_t c_jt]
  = β q̄ E_(j,t)[r_j g_t c_jt]
```

因此q包含两个可分辨对象：整体系数q̄和均值为1的相对joint分配r。**如果**uniform取q_j=1、与max-normalized DeLeva使用同一β，而至少一关节q_j<1，DeLeva同时降低整体系数。这是原式允许的一种执行解释，**不是断言不可访问的官方实现确实未配平**。

两关节符号见证q=(1,c)，0<c<1：q̄=(1+c)/2，r=(2/(1+c),2c/(1+c))。直接uniform/q比较同时动了强度与各向异性；无需拟合数据便可辨出混合干预。

另一个可能实现是L=(Σwc)/(Σw)。在分母正且不另加改变语义的clamp时，全局乘q̄会抵消，此时上述“整体强度也不同”的判断不适用。**论文E_(j,t)记法没有认证实际归约是哪种，不能选择最方便的一种当成源码事实。** 全零有效支持还须明确skip规则。

本轮判决为 **H_ANATOMY_ISOLATED=NOT_IDENTIFIED**。它否定的是“当前证据已经单独认证解剖学分配”的推断，不是证明真实收益全部来自较弱正则，也不是否定原生对照总效应。[强度分解证书](../../logs/c010_inertial_beat_dose_gate_JSON_20261109_v1/dose_factorization_certificate.json)。

匹配平均权重也不等于匹配真实loss、梯度范数、优化步长或物理jerk。不同q与残差的相关性、decoder Jacobian仍可改变作用方向；这些正是相对分配可能有用的部分，不能通过事后按测试loss重标定把它抹掉。

## 学习门控会增加另一条降低loss的通路

固定decoded残差c，令C_t=mean_j(q_j c_jt)。非加权均值下：

```text
L = (β/T) Σ_t (1−Ψ_t)(1+αv_t) C_t

∂L/∂Ψ_t |_(C固定) = −(β/T)(1+αv_t) C_t ≤ 0
∂L/∂v_t |_(C固定) =  (βα/T)(1−Ψ_t) C_t ≥ 0
```

若权重本身参与反传，单独降低这个项不一定先改变motion：提高semantic gate或降低variance也可降低它。**这是固定残差下的偏导，不是网络实际总梯度，更没有观测到真实gate逃避或塌缩。** 语义监督、KL、融合及共享参数的其它通路都可能抵消、约束或改变这种作用。

若对g作stop-gradient，直接权重偏导消失，但gate随其它目标更新时，未来的有效权重仍可变化。若每个实验臂重新学gate，所估的是“该权重连同门控适应”的包效应；它不同于同一个固定外生gate下的直接joint分配效应。

若采用按权重和归约，L=N/S，S=Σw>0，对任一控制η有：

```text
∂L/∂η = Σ[(∂w/∂η)(c−L)] / S
```

直接梯度依赖中心化残差，符号不再由上面的未归一化式决定。实际归约未知，所以两种条件结论分列保留，不混写。

“冻结decoder”也不等于阻断motion loss到generator的梯度。对可微x=D(z_θ)，固定D参数仍有输入Jacobian J_D；梯度含J_zᵀJ_Dᵀ(D²)ᵀWD²x。相反，hard argmin索引通常导数几乎处处为零，是否采用STE、soft/continuous decode或其它代理，须看实际通路。这里均未取得实现见证，不能宣称梯度成功，也不能宣称官方训练坏了。[门控/解码梯度证书](../../logs/c010_inertial_beat_dose_gate_JSON_20261109_v1/gate_and_decoder_gradient_certificate.json)。

## 可证伪的分解对照与当前准入

一个能继续识别的概念设计需要：

1. 固定active joints、有效差分模板、坐标/FPS/dt/归约、相同gate/variance及decoder反传通路；清楚区分固定gate和各臂自适应gate。
2. 对q做均值1归一化，或把uniform scalar匹配q̄，排除整体系数差后比较uniform与相对权重r。
3. 另设预先指定的joint-assignment permutations，保持q多重集、有效支撑及双侧规则；比较正确分配与这些sham，区分“具体解剖位置”与“一般各向异性”。一次任意shuffle不认证所有解剖学优越性。
4. 分开估固定门的直接效应和允许门控适应的包效应。保留原九项与姿态、局部/整段幅度、E/G、手部以及训练/推理全部成本，不能只看native FGD或LDLJ。

这是识别结构，**没有选择样本/更新/时限/资源，没有可执行合同或启动授权**。不得以观测残差/测试输出调系数来追求“相同loss/梯度”，那会改写干预并掩盖目标分配作用。[对照与准入](../../logs/c010_inertial_beat_dose_gate_JSON_20261109_v1/identifying_controls_and_admission.json)。

与当前任务还存在两个实质差别。原完整九项的acc/jerk是对GT的旋转Log时间量误差，并保留sem、support及反归一化定义；native IBP是decoded rot6d的绝对二阶差分正则，不能把“当前已经有acc”或“新增inertia”当作相同目标。当前原九项及冻结源码仍按[v42](2026-11-09-c010-results-discussion-draft-v42.md)和[逐行证书](../../logs/c010_original_nine_population_compatibility_JSON_20261109_v1/frozen_nine_source_certificate.json)保留，未做改权或复算。

其次native式未显式除Δt²；固定30fps可吸收进系数，但跨帧率平方二阶导数的尺度在光滑局部关系中涉及Δt⁻⁴，不能直接沿用同一数字。训练期decoder/backward、门控、分布式与内存成本也不能被“不增加推理计算”一句抹掉；本轮没有测这些代价。

当前 **NOT_ADMITTED_DIRECT_IBP_TRANSFER**。没有新的动作质量直接反证重开旧平滑、语义重权、AE/教师或训练准备。自然度、协调和实际主要根因仍未识别；也没有永久禁止将来依据新证据有界训练。

## 本轮减少的未知与唯一下一步

新明确了：v4补充新增了训练设置；但总归约、关节映射及gate/decoder梯度仍未知；原生uniform/DeLeva不能自动单独定责为质量分配；固定残差下门控也可能改变正则值。以上均为来源/解析结果，不是CPU路径成功或动作改善。

唯一下一单元：**检验native rot6d“恒坐标速度”正则是否具有物理恒角速度应有的零空间，并分析它与原监督角运动误差的目标差别。** 使用远离切口的合法同轴SO(3)、明确Δt和精确有限差分，给出可证伪物理对照或拒绝直接解释；不重做旧旋转桥、时钟warp或本轮dose审查。不创建模型、数组、runner或准备队列。[冻结下一单元](../../logs/c010_inertial_beat_dose_gate_JSON_20261109_v1/next_single_unit.json)。

I/AT各755更新、v5三比较1115/1039/1268回退、六比较17340成本/30核心及全部STOP保持；H_P_DEFICIT_ONLY=false。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags及IO11/observer UNKNOWN、32MiB/原连续180s NOT_CERTIFIED、helper创建身份NOT_RECORDED；v41/v45准备STOP和退役helper身份不改。研究/远端传输均0，本地文字分析墙钟单列，旧余额不成新预算。[发布入口](../../logs/c010_inertial_beat_dose_gate_JSON_20261109_v1/final_state.json)。
