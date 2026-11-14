# C-010 表情读出的非对称性可以与正确联合输运、稳定可逆并存

2026-11-08。接续[两个E9状态的实际读出几何](2026-11-08-c010-learned-readout-geometry-result.md)，完成事前选定的固定2E+1G Gaussian解析判别。**构造成立：表情内部的反对称环流，加上相应手势补偿，既保持原独立桥的整条联合边际密度，又给出非对称、全程稳定可逆的clean读出。** 因此实测“不是理想条件均值”不能单独归因为信息损失或坏输运，也不准入Jacobian对称化修法。

这是新参考反例，不是项目实际场的通过证书。旧二维(E,G)参考的E块只有一维，无法承载E内部反对称项；本次只增加这个最小必要维度，没有重跑旧时间/相关参数网格。没有新模型、动作数组、随机样本、VJP、更新或质量测量。

## 一、固定原桥和构造

坐标顺序为(E1,E2,G)，不是项目张量的(G,E)。外部C固定，t=0为clean、t=1为source。取独立Y、Z：

    Y ~ N(0, Sigma), Sigma=[[1,0,1/2],[0,1,0],[1/2,0,1]]
    Z ~ N(0,I), X_t=(1-t)Y+tZ
    s=(1-t)^2+t^2, r=(1/2)(1-t)^2, rvec=(r,0)^T
    C_t=[[s,0,r],[0,s,0],[r,0,s]]

固定omega=1/4，不从实测矩阵拟合其大小。令：

    Omega=[[0,-omega],[omega,0]], alpha=s'/(2s)
    h=s-r^2/s, q=h'/(2h)
    A_E=alpha I+Omega
    beta=(rvec' - A_E rvec - q rvec)/s
    v_E=A_E E, v_G=q G+beta^T E

这是三角场：E不读取G，G可以读取E。beta2=−omega*r/s是新增环流所需的跨分量补偿，不是对所有输出统一加增益。

## 二、全时间密度证明，不靠单点协方差猜测

令W_E为二维标准Gaussian、W_G为独立一维标准Gaussian，R(theta)为二维正交旋转。显式线性映射为：

    E(t)=sqrt(s(t))*R(omega*(t-1))*W_E
    G(t)=(r(t)/s(t))*E1(t)+sqrt(h(t))*W_G

这个F_t在t=1等于单位映射，且直接计算得到Cov(F_t W)=C_t，均值为0。对上式求导，E'=A_E E；G系数整理后正是上述q和beta。因此从t=1向0运行同一平滑ODE，得到每个t的完整Gaussian密度与原桥边际一致，两个端点也正确。

这不要求流的确定性端点耦合等于原独立随机Y/Z耦合，也不认证任何有限步RK4。正确的是同一边际密度路径，不是同一条随机桥样本轨迹或配对GT重建。

另以协方差方程逐块核对：

    B C_t+C_t B^T=C_t'
    E/E:  s*(A_E+A_E^T)=s' I
    E/G:  A_E*rvec+s*beta+q*rvec=rvec'
    G/G:  2q*s+2beta^T*rvec=s'

正定与平滑性不只在采样点成立：

    s >= 1/2
    lambda_min(C_t)=s-r=(3/2)*(t-1/3)^2+1/3 >= 1/3
    h=(s-r)*(s+r)/s >= 1/3

故所有分母全程非零，F_t可逆、系数连续有界。Gaussian在线性ODE下仍为Gaussian，所以这里的均值/协方差等式足以给出全密度证明；对非Gaussian真实动作，仅几个矩相同没有这个结论。

## 三、读出既非Bayes均值又可稳定保留输入

原E-only Bayes clean均值为m*(E)=[(1-t)/s]E。当前场给出的读出则是：

    m_hat(E)=E-t*v_E=M_t E
    M_t=kappa I-t Omega, kappa=(1-t)/s
    det(M_t)=kappa^2+t^2 omega^2
    M_t^T M_t=(kappa^2+t^2 omega^2)I

内部t的Jacobian不对称，因此不满足理想Gaussian条件均值的必要几何。但因为s<=1：

    det(M_t) >= (1-t)^2+t^2/16
             = (17/16)*(t-16/17)^2+1/17 >= 1/17
    ||M_t^-1||_2 <= sqrt(17)

这是全程稳定可逆的线性读出；给定t，它不丢失E输入的任何信息。G场也确实可以写成只读取(G,m_hat,t)的形式：v_G=qG+beta^T M_t^-1 m_hat。这使构造与clean-feature的三角前向可见性相容，不是在证明时偷偷给G增加反向边或真值特征。

t=1时理想均值为0，而本构造读出为−Omega E，仍可逆；它保留的是source噪声，不代表这些噪声对目标有用。此时r、beta均为0，G不依赖这份噪声，联合source仍正确。t=0时M=I。

## 四、精确中点与有判别力的对照

t=1/2时，全部使用精确分数：

    B=[[0,-1/4,0],[1/4,0,0],[-16/15,-1/16,4/15]]
    C=[[1/2,0,1/8],[0,1/2,0],[1/8,0,1/2]]
    C'=[[0,0,-1/2],[0,0,0],[-1/2,0,0]]
    M=[[1,1/8],[-1/8,1]], det(M)=65/64

| 固定参考操作 | 连续性残差的E2/G坐标 |
|---|---:|
| 完整构造 | 0 |
| 保留E环流、删去对应beta2补偿 | +1/32 |
| 删去E环流、保留原G场系数 | −1/32 |

后两项的E/G对称坐标同值，其余残差均0。它们说明局部修改一个分支可能破坏正确的联合传输；这里“固定G场系数”指物理坐标中的线性场，不冒充修改实际网络clean-feature后其G输出仍不变的干预。

完整构造相对E-only marginal Bayes的E坐标FM平方风险增加2s*omega²，在中点为1/16。代价没有隐藏：正确密度不要求点回归风险最低，非Bayes并不保证更好的完整九项。该数字不是实际训练loss、动作质量或推荐损失权重；原其它辅助项及真实条件分布都未认证。

## 五、实际核验与证据边界

[一次标准库脚本](../../assets/analyze_c010_triangular_expression_circulation_v1.py)原生退出0，内部耗时.0018521999999999983秒，低于事前5秒上限；只读前轮当前标量回执/记录、SHA绑定与自身源码。程序用分数多项式核对清分母后的全时间恒等式、独立h导数、中点全矩阵与两个拒绝对照、两个端点和正定/逆界的平方恒等式。一般ODE/Gaussian解释及F_t公式为本记录的书面推导，不声称代码是形式化证明器。

[result.json](../../logs/c010_expression_circulation_reference_CPU_20261108_v1/result.json)保留所有分数与绑定；[final_state.json](../../logs/c010_expression_circulation_reference_CPU_20261108_v1/final_state.json)保存读回。没有远端角色、Torch/NumPy、项目数组/模型、随机抽样、数值ODE、VJP/更新或质量评分。本地短命令仅原生完成，未另登记创建身份，不补生命周期认证或旧神经恢复。

实测E9的反对称项仍然存在，但此反例削弱的是其因果归因：它可能与正确输运、信息保留共存。没有证明E9具有上述G补偿，也没有证明E9读出可逆，不能拿参考反例替实际网络开脱。自然度NOT_MEASURED、协调NOT_ESTABLISHED、历史neural最终RNG/flags UNKNOWN、原I/AT所有收益退化和STOP保持。

## 六、唯一下一工作单元

不继续扩Gaussian维度/omega/风险网格，不对称化或更换clean特征。下一转向当前证据尚未覆盖的**表情状态→手势完整后缀传递**，检验一个具体的局部强机制，而非继续测“像不像Bayes”。

已按当前入口引用核对[旧后缀](2026-11-08-c010-e9-temporal-suffix-response-result.md)及[频率分解](2026-11-08-c010-suffix-frequency-body-transfer.md)：旧方向只作用于24个G臂坐标，表情零响应由G→E缺边解释，没有测反方向。另核对[已关闭known-expression屏蔽](2026-10-24-c010-known-expression-paired-inference-result.md)：那是另一父点、多窗口已知prefix特征抑制，不是E9/cold/prefix0实际ODE状态的E-only微扰。本项不重开该消融或旧G方向>=2已否定命题。

新完整单元的[固定问题与准入边界](../../logs/c010_expression_circulation_reference_CPU_20261108_v1/next_expression_suffix_question.json)：同两合法E9 cold条件/原噪声与RK4/50，重建各自实际t=.5状态，G保持不变、只给51E通道uniform×DCT k1/k33施加±.05/±.025，完整积分25步。固定2baseline+16后缀、2000根前向、0VJP/更新；旧中间状态未保存，400 baseline前向是新分叉控制所必需，不能伪称复用现成状态。报告全部原分组/支持/频带及有符号/双档响应，不混合G/E单位为总分。

因果问题是“固定高频E扰动是否经原三角通路被后缀选择性传到手臂，强于同范数低频E扰动”。事前保留>=2的强相对传递门与双幅线性/微小响应判据，全部非质量门；即使支持，也不能分摊实际抖动份额或准入治疗。一次独立owner300/worker270秒，原资源与共享quota，准备/传输另计，不用旧余额；实现、局部新连接验证、单次运行、恢复退出须作为一个完整单元接续。新入口/root/claim本轮均未创建，不因这个解析结果自动启动第二项研究。
