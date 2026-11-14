# C-010 结果与讨论 v74：中点响应不能识别完整采样响应；冻结配置为50步RK4

2026-11-09，完成[v73](2026-11-09-c010-results-discussion-draft-v73.md)唯一后续的来源与手工代数审查。**H_SINGLE_MIDPOINT_RESPONSE_SUFFICIENT=false，范围为冻结求解器所作用的一般条件向量场；实际E9能否实现反例、真实增益响应与动作质量仍UNKNOWN。** 本轮没有模拟、模型/特征/权重读取、远端命令或新执行预算，不重启v73。

先更正v73下一步的一处前提：逐字节核验的原config为fm_solver=rk4、fm_sample_steps=50，而非60步；原采样循环每步四次joint根调用，故每窗200 NFE。旧“full60”标签不能据此解释成求解步数，旧文件不改写。配置/源码不认证某次历史运行的CLI覆盖、最终RNG或flags。[冻结来源证书](../../logs/c010_solver_midpoint_identifiability_JSON_20261109_v1/frozen_solver_source_certificate.json)。

## 实际采样程序及前缀语义

原FlowMatching.__init__选择显式fm_solver，sample_steps读取配置；sample/sample_with_inpaint使用torch.linspace(1,0,steps+1)，令t_i为该数组第i项、h_i=t_(i+1)−t_i，i=0,…,49。网络时间为1000t。每步的四个场点为：

1. k1=v(x_i,t_i)；
2. k2=v(x_i+h_i k1/2,m_i)，m_i=(t_i+t_(i+1))/2；
3. k3=v(x_i+h_i k2/2,m_i)；
4. k4=v(x_i+h_i k3,t_(i+1))；x_(i+1)=x_i+h_i(k1+2k2+2k3+k4)/6。

sample_with_inpaint在步首、k2/k3/k4输入都施加C_t(x)=P x+K[(1−t)GT+tη]；K是known mask，P=I−K。最终known区硬替换GT。η是独立的noise_for_gt抽样，img另抽初始噪声；不能把一次训练桥Z或重置一个seed本身当作历史采样全状态重现。普通sample没有这个逐stage夹持，只把y规范化传入模型，不能混称两条入口。[原始冻结源码](../../logs/c010_solver_midpoint_identifiability_JSON_20261109_v1/models__flow_matching.py.source.txt)。

配置transition_blend=0、rotation_speed_limit_deg=0、rotation_smoothing_strength=0，所以此配置的释放blend与可选旋转repair在源级直接返回，不改变自由区；不是永远忽略后处理。固定known20且mask同跨增益时，K和η独立于增益，故自由区反例不会被known硬替换清除。

v72桥点X=(1−τ)x0+τZ，τ=0.5，是提供训练目标及Z所定义的状态，未证等于采样器第25步或任何stage状态。即使网络时间碰巧相同，输入状态也未认证相同。下面特意使用不依赖x的场，消除这一额外差异；因此反证不靠桥点离轨来成立。

## 同一求解器上的两向反例

以下是**手工实数代数**，不运行torch、数组或数值积分；浮点舍入、控制阈值与E9精确可实现性均未验证。取非零固定q，Kq=0；q可只占自由gesture输出，不需要修改已知前缀。令合成场v_g(x,t)=(g−1)a(t)q，两增益g1=1、g2=2，初始img、GT、η及其它条件完全相同。它是抽象条件场，不是声称已找到一套E9参数或真实Mel编码。

由于场与x无关，两个中间stage虽有不同状态，k2/k3的增益差都只由a(m_i)决定；夹持对Pq无影响。定义源码网格上的正向权重泛函

Q(a)=Σ_i [−h_i/6]·[a(t_i)+4a(m_i)+a(t_(i+1))]。

在实数解释下，h_i<0、首尾为1与0，故Q(1)=1；完整采样输出的自由区差为Δx_end=−Q(a)q，而中点场差是Δv_mid=a(1/2)q，同一固定桥的端点代理差则是−(1/2)Δv_mid。

**漏检反例。** 取b(t)=(t−1/2)²。中点b(1/2)=0，故整个固定桥点的场与端点代理增益差均零。然而Q(b)>0：权重非负，网格至少含t=1、t=0处的严格正值，所以Δx_end=−Q(b)q≠0。理想均匀网格上，RK4对这个与状态无关的二次时间函数退化为复合Simpson，精确积分给Q(b)=∫₀¹(t−1/2)²dt=1/12。这个数是手工公式，不是FP32实测。

**抵消反例。** 仍用同一源网格，取a(t)=1−b(t)/Q(b)。有a(1/2)=1，中点响应为q、桥点代理差为−q/2；但Q(a)=Q(1)−Q(b)/Q(b)=0，完整输出差为零。理想均匀网格对应a(t)=1−12(t−1/2)²。该定义用源网格的符号泛函，因此不需要假装torch.linspace的FP32节点精确等距；在实际浮点程序中是否逐位抵消仍UNKNOWN。

由此，单点的零/非零响应均不充分判定完整采样的零/非零响应。这个一般性反证不证明E9有漏检或抵消，不关闭有限case局部响应的科学价值，也不把“未检出”升级成总体不变性。源程序的200 NFE成本不可能由一次桥点测量免费取代。[手工反证证书](../../logs/c010_solver_midpoint_identifiability_JSON_20261109_v1/manual_counterexamples.json)。

## 相同差的范数也不能判定时间抖动或幅度

输出有34帧，known为0:20、自由为20:34。取一个单位通道方向u，自由14帧上分别令q_slow[j]=u/√14、q_fast[j]=(−1)^(j−20)u/√14，已知帧均零。两者全张量L2范数相同、每帧差的模相同；在四帧都位于自由区的三阶时间差分上，slow为0，fast逐项模为8/√14。同样成立于已提交20:30中四点均在该段内的差分，不依赖lookahead。

这只区分原坐标三阶差分的方向与支撑：常数自由偏移仍可产生姿态/边界误差，交替值的感知自然度并未测量。它不是当前47关节真实角运动学的数值反例，也不宣称等范数等物理幅度。表达式说明必须保留时间结构、物理姿态/幅度、表情和协调等独立证据；低loss或场差norm不能替代它们。[时间方向证书](../../logs/c010_solver_midpoint_identifiability_JSON_20261109_v1/temporal_direction_certificate.json)。

对于真正依赖x的已训练场，stage差还要通过各stage的状态Jacobian传播，既可能放大也可能抑制；一个桥点的输入增益差未给出这些传播量。本文没有计算Jacobian、VJP或任何参数梯度，不重开已关闭路线。

## 收益、退化、代价和剩余未知

本轮消除了三项解释歧义：50步RK4与200 NFE的源码基准；known夹持不消除自由区积分反例；单桥点双向不充分性及等范数不同时间方向。收益是防止把有限局部响应写成完整轨迹根因，**没有姿态、幅度、表情、协调、自然度或全部动作质量收益**。

没有增加采样、训练或算力。若未来仅比较两个完整原生窗口，源级已有2×200=400次joint调用，仍未包含身份控制、损失、质量评估、加载与退出成本；这是成本下界说明，不是新实验准入。原50步RK4并不因本轮反例被判“不好”或获得改solver授权。

v73配额/footprint、部分helper source/exit、原始错误字节未知与STOP原样保留；I/AT各755更新、v5回退1115/1039/1268、六比较17340成本/30核心、H_P_DEFICIT_ONLY=false，自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags与IO11/observer UNKNOWN、旧32MiB/180秒NOT_CERTIFIED、旧helper身份NOT_RECORDED不变。

## 唯一下一

**ONE_FROZEN_TRIANGULAR_STATE_ERROR_TRANSPORT_SCREEN**：只读冻结UniDiffuser._forward_impl与x0条件/前缀源码，手工推导自由E状态误差与E预测场误差传到G条件值的两个不同通路，以及其在RK4 stage内的传播条件；检验“detach使采样时E误差不能传到G”和“减小E场误差必定减小G终点误差”两个命题，区分源码保证、一般条件场反例及E9未知。完成一个明确可证伪的机制筛选，不做VJP、模拟、载荷读取、远端、实现重试或训练。[下一单元](../../logs/c010_solver_midpoint_identifiability_JSON_20261109_v1/next_single_unit.json)。
