# C-010 clean表情均值：理想条件下可保留信息，实际读出不能自动继承

2026-11-08。完成[冻结问题](../../logs/c010_support_statistics_provenance_CPU_20261108_v1/next_denoiser_information_question.json)。**“只传clean表情均值必然丢失手势需要的带噪表情信息”不是一般结论。** 在固定C、独立Gaussian噪声和明确支持条件下，理想条件均值可保留有效输入信息，支持秩亏本身也不推翻它。但原完整九项学得的X_E−t*v_E并未因此获得充分性证书；很小的回归误差也不足以提供这个证书。

本轮只有原始文献、冻结源码及标量/概率推导，无模型、数组、JVP/VJP、训练、生成或新质量测量。不重开x0/velocity条件、反向边或detach消融。

## 一、原始依据及本轮推导的边界

核验Dytso、Poor、Shamai的[作者原稿](https://www.princeton.edu/~adytso/papers/EB.pdf)第III节Theorem 1及第V节Proposition 1：在独立正定Gaussian噪声模型中，条件均值的Jacobian由条件协方差和噪声协方差的逆给出。作者稿采用输出为行/输入为列的Jacobian约定。[arXiv入口](https://arxiv.org/abs/2104.01883)当前列v1/2021-04-05。另一路期刊全文镜像取回超时，未把其全版记为已核验。

下文是本轮将该恒等式缩放到原桥、固定外部C并处理支持/信息充分性的推导，不把这些项目结论归于原作者，也不声称是新数学或形式化证明。

## 二、先区分E-only后验与不合法的joint后验

固定外部C=c和0<t<1，令a=1−t、b=t，X_E=aY_E+bZ_E，Z_E为独立标准Gaussian。假设条件二阶矩有限，C不包含本次自由源噪声；给定C后，源E/G噪声彼此独立且独立于clean联合目标。

    m(x)=E[Y_E | X_E=x,C=c]
    D_x m(x)=a/b² * Cov(Y_E | X_E=x,C=c)

这里没有使用当前X_G来算表情后验，不能替换为之前joint Bayes A_E。可直接从posterior权重exp(-||x-ay||²/(2b²))微分得到同式；权重严格为正，posterior与原条件prior拥有相同零测集。

原E-only平方FM总体最优v_E*满足m(x)=x−t*v_E*(x)。这只在指定可用信息及总体最优条件下成立，不是任意网络输出的恒等统计解释。原源码确实计算detach(X_E−t*v_E)，但完整九项、有限优化及压缩的音频特征没有被证明实现此条件均值。

## 三、全维与秩亏支持分别处理

设Y_E条件支持的最小本质仿射包为y0+L；L是其中可能变化的线性空间。

若L为完整环境空间，则任何非零u的u^T Y_E都不是prior-a.s.常量。Gaussian似然严格为正，posterior也不可能突然把它变成常量，因此u^T Cov(Y_E|x,C)u>0。Jacobian处处正定。

不能只凭“Jacobian非奇异”就断言全局可逆；此处还有对称正定的特殊结构。令x−x'=u，在连接它们的直线上积分：

    (m(x)-m(x'))^T u
      = integral_0^1 u^T Dm(x'+s*u) u ds > 0  if u!=0

故m严格单调、全局单射，并在其像上有连续局部逆拼成的逆；不要求它满射整个环境空间。

若L秩亏，把x分解成L与L正交方向。Y_E的正交分量是给定C后的常量，posterior只依赖P_L x；m的变化也只在L中。相同证明在L上成立。环境映射可能不单射，但丢掉的是：

    P_Lperp X_E = a*P_Lperp y0 + b*P_Lperp Z_E

这部分Gaussian噪声在给定C后独立于clean联合目标、L内噪声及gesture噪声。理想m仍能恢复有效的P_L x。

因此对任何手势相关可积量H(Y_G,Z_G)，在这些假设下：

    E[H | X_G,X_E,C,t] = E[H | X_G,m(X_E),C,t]

即加入当前X_G后也没有丢失相应posterior信息。L可以为0；若clean E给定C本来确定，原X_E只是与G无关的独立噪声。没有据此断言实际条件支持的L或rank，更没有依赖上轮不可恢复的std来假定满秩。

此推导也不保证实际gesture网络能学习逆映射、有限精度下可稳定恢复，或输入音频embedding保留了理论中的完整C。

## 四、信息保留不等于稳定反演，端点不能套内点公式

严格单射不提供统一正的最小特征值。posterior方差可趋近0，逆映射可严重病态；数值舍入或学习误差可能改变结论。常见的“处处局部可逆”也不够：例如(exp(u)cos(v),exp(u)sin(v))的Jacobian行列式处处正，却因v周期性而非全局单射。

在t=1，X_E=Z_E本就独立于clean联合目标，理想均值退化为E[Y_E|C]常量，不是丢掉了原本对G有效的信息；内点的单射公式不能在a=0照搬。在t=0，X_E=Y_E，理想均值就是该clean值；b=0时不套协方差除b²公式。实际源码在有限v时X_E−0*v_E=X_E，但这不是前轮RK4端点误差问题的修复或runtime验证。

## 五、一个非Gaussian例和小误差仍折叠的反例

取S等概率±1，Y_E=S、Y_G=S，E/G各用原独立Gaussian噪声，固定t=1/2。理想E-only条件均值为：

    m(x)=tanh(2x)
    m'(x)=2*sech²(2x)>0
    P(Y_G=+1 | X_E=x_E,X_G=x_G)=logistic(4*(x_E+x_G))

理想“均值”保留了posterior的有效参数，不因两种clean模式被平均就自动丢失相关信息。秩亏扩展示例Y_E=(S,0)给m=(tanh(2x1),0)，丢掉x2的独立噪声而保留G需要的信息。这不是旧Gaussian时间网格的重跑。

现在只构造一个固定近似，不拟合、不搜索：

    m_hat(x)=tanh(2x)-.01*sin(1000x)
    |m_hat-m| <= .01，E|m_hat-m|² <= 1e-4
    v_hat=(x-m_hat)/t
    E[(v_hat-v_E*)²] <= 4e-4 at t=.5

m_hat'(0)=2−10=−8，而x=pi/1000处导数为正。更直接地，m_hat(0)=0，m_hat(pi/2000)<0，m_hat(pi/1000)>0，符号可用tanh(u)<u及pi<4严格确定。

于是每个介于该负值与0之间的输出，都对应两个不同的正输入分支；不是只在一个概率为0的点碰撞。输入Gaussian混合密度处处正，几乎所有这些输出的分支权重均正，而对应真实posterior概率不同。即使给定有限X_G，这些分支仍给不同的logistic(4*(x_E+x_G))，因此近似读出不再是相同充分统计。

本例说明小的值误差/平方风险不能保证信息性质或Jacobian性质。1000是带噪状态标量坐标中的解析频率，**不是动作时间Hz、输出jerk或真实网络测量**。没有说项目学得了这个振荡，也没有用反例要求高频正则、增益或投影。

## 六、对当前研究的具体取舍

1. 理想条件下的均值并不必然是信息瓶颈，不能仅因源码传clean表达就认定抖动/幅度失配由“均值压缩”造成。
2. 理想充分性也不能替当前完整九项网络辩护；实际读出是否具有相应几何/近似性质未测，shared参数、条件压缩和有限优化仍未知。
3. “通过理想性质”不等于分布传输正确；“违反理想均值性质”也不等于信息已经丢失或动作质量失败。正确传输可以采用非Bayes场，之前三角参考不因此被否定。

本轮减少了“均值这个表示本身是否必然丢掉相关信息”的不确定性：在上述条件下，不能据此认定必然丢失。留下一个可直接被实际只读诊断反驳的假说：**当前clean读出是否至少具备理想均值要求的对称半正定局部几何。**

[新标准库标量核验](../../assets/analyze_c010_denoiser_information_v1.py)一次原生退出0，耗时.0026729秒，核对源身份、固定非Gaussian恒等式及反例符号；一般定理是上面的书面证明，不声称程序形式化验证了它。结果/文献边界及最终SHA见[result.json](../../logs/c010_denoiser_information_CPU_20261108_v1/result.json)、[final_state.json](../../logs/c010_denoiser_information_CPU_20261108_v1/final_state.json)。无NumPy/Torch、项目数组、模型、随机抽样、JVP/VJP、更新、远端角色、生成或质量测量；未另登记本地创建身份，不补独立生命周期认证。

原I/AT收益退化及五核心/2890代价、自然度NOT_MEASURED、协调NOT_ESTABLISHED、历史neural最终RNG/flags UNKNOWN、所有STOP/claim保持。

## 唯一下一步：一次有界的实际读出几何核验工作单元

下一不继续扩参考或重开条件消融。对原E9、两个既有合法train输入、原固定noise、无prefix、t=.5，固定表情DCT k1/k33方向，检验J=I−t*D_XE v_E的2维压缩矩阵是否满足必要的对称/半正定条件。若数值上明确违反，能反驳这些状态/方向上的“当前读出等于理想Gaussian后验均值”假说；若未违反，也不能证明全局可逆或信息充分，更不构成质量晋级。

完整单元包括独立当前角色/精确输入和科学计数合同、仅验证新input-VJP连接、一次远端核验及恢复/退出，避免拆成多轮接口准备。只在当前合同与资源能满足原边界时按既有自主授权执行；本轮未激活、未创建新root/claim，不复用任何旧零更新验收身份。固定18根前向、4次仅对输入的VJP、0参数VJP/优化器/采样/质量；新独立300秒owner/240秒worker上限，不复用旧余额。细则与数值保护见[next_learned_readout_geometry_question.json](../../logs/c010_denoiser_information_CPU_20261108_v1/next_learned_readout_geometry_question.json)。不得改源、默认推理或依据结果自动重训。
