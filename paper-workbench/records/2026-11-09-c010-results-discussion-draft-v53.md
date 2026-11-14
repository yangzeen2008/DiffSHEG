# C-010结果与讨论v53：现有BEAT评价路径不能作为合格的联合FMD配对诊断

2026-11-09。完成[v52](2026-11-09-c010-results-discussion-draft-v52.md)冻结的[现有联合编码器资格审查](../../logs/c010_coordination_scope_JSON_20261109_v1/next_single_unit.json)。**当前审查到的路径不准入联合FMD/配对敏感性评分：冻结配置虽含net_dim_pose=192，实际BEAT评价构建器却将输入改为141维手势；精确e_path本地缺失；其它小文件/零字节占位没有联合训练来源证书。** 另外，现有34帧head不能原样接收完整60帧捕获，尚无合格的全支持切分与统计合同。

这是一次完成的来源/适用性拒绝，**不是“全局不存在联合编码器”或新动作质量负结果**。不读权重tensor、不改路径、不下载/补训AE、不造随机编码器，也不继续准备版本。自然度和协调保持未知。[证据入口](../../logs/c010_joint_FMD_eligibility_JSON_20261109_v1/final_state.json)。

## 消费既有审计，不重复旧模型或旧分数

[9月FGD来源审计](2026-09-25-legacy-fgd-provenance-audit.md)和[指标口径审计](2026-09-25-metric-definition-and-claim-boundary.md)已指出旧FGD模型/评估器身份缺口、总体嵌入距离与旧逐clip统计不能混用、v5 no_fgd表示未计算，以及当时未建立可复现的FMD/FED流水线。本轮消费这些证据，不复算旧FM_v6/DDPM对比，不重命名模型、读取历史动作或加载任何checkpoint。

本轮只复核**当前冻结I/AT来源**与当前本地精确路径metadata，以免把9月观察无条件当作今天实况；原旧状态不重写。[主比较manifest审计](2026-09-25-main-evaluation-manifest-readiness.md)后段已经记录来源映射阻断解除，因此没有把它早期“缺3窗映射”的旧阻断重新激活。

## 冻结路径有直接的维度反证

原source ZIP仍为211288字节、SHA `666dc56a75c83715064a0f8689ce1aedc077242382faa8f3a58e984c2693b608`。本轮从中只提取四份源码文本：runner、motion_autoencoder、trainer及FIDCalculator；原config的SHA保持`7cd435b6c3903920555a1782ee2eb7a920b1fab34c05a5b9460174cf95ef88f3`，未以当前修改过的trainer替换历史实现。

| 层次 | 冻结行为 | 本轮判决 |
|---|---|---|
| config | no_fgd=true；生成net_dim_pose=192，split_pos=141、E51、n_poses=34 | 联合生成维度不能证明联合评价已启用 |
| runner:179–189 | build_fgd_val_model复制opt；非expression-only时强制eval_opt.net_dim_pose=split_pos，AA配置为141 | 该BEAT入口是G单模态编码器，不是joint192 |
| runner:295–302 | 即使生成是G+E联合AA模型，e_path仍选ges_axis_angle_300.bin | 文件路径与源注释均指手势评价；不能仅看net_dim_pose=192或改名FMD |
| trainer:835–857、1325–1327 | 非expression-only先取normalized_axis_angle；若允许FGD，则送前34帧给eval_model | 没有把E51拼回该特征入口 |
| trainer:1268–1271 | 有前缀future验证要求no_fgd；配置实际也关闭 | 未计算不是零值，更不是协调通过 |
| datasets/data_tools:417–426 | 汇集输入嵌入后一次估均值/协方差并算Fréchet距离 | 不是逐clip值的mean/median/min；函数名不能认证特征语义 |

相关成员SHA：runner `105793f4d816eb17bc185da669932673c7af103f27aa7ab819b19b485a769ed8`；AE `0eb71ab272b05876147e6d9942682666e912b288b2c276325cd18eda6b469934`；trainer `f1031670b05043a06773a84b680ae143ab99b00c5e247453418649f21f395524`；data_tools `1660547a937b334645f47e2ed7ce69658d48465e311c332f322cc15bfb42d6d2`。[原行号与摘录](../../logs/c010_joint_FMD_eligibility_JSON_20261109_v1/source_shape_certificate.json)。

## 当前本地文件观察：只看目录和长度

| 精确候选/位置 | 本轮metadata观察 | 不能据此推断 |
|---|---|---|
| config的sync_v3_principal_v4/weights/ges_axis_angle_300.bin | weights目录本地不存在 | 不表示授权LAN或其它未检查位置也不存在；本轮不联系服务器补找 |
| 旧beat_4english_15_141/weights目录 | 本地不存在 | 不恢复旧FGD主张或旧模型搜索队列 |
| feature_extractor/ges_axis_angle_300.bin | 仍为0字节 | 不能加载或覆盖占位 |
| feature_extractor/gesture_autoencoder_checkpoint_best.bin | 782695字节 | 非空不等于BEAT/joint192/当前归一化或合格SHA来源 |
| feature_extractor/train_h36m_gesture_autoencoder/同名bin | 782695字节 | 同大小不等于同内容、同训练集或同模型；目录名也不是训练证明 |
| checkpoints/vae | 本地目录不存在 | 不证明其它命名位置没有AE |

另外仅在checkpoints根及checkpoints/beat的**直接子目录名**中查找vae/autoencoder/embedding等候选名，没有命中；这不是递归全盘清单或全局不存在性证明。没有读取bin/tar/pth内容，也没有为取得权重SHA重新通读其body；权重SHA/内部shape/训练划分在这份证书中保持UNKNOWN。上述文件、零字节资产与用户改动全部保留。[有限范围清单](../../logs/c010_joint_FMD_eligibility_JSON_20261109_v1/weight_inventory_metadata.json)。

生成器config的mean/std路径只是生成/训练数据归一化声明，不认证任何AE用了同一统计。旧审计提及的手势编码器训练说法，也不能给未定位的joint192权重补训练数据/holdout证书。未核验的归一化、训练数据与当前评价重叠均不填成“通过”。

## 窗口、特征确定性及统计适用性

原AE的PoseEncoderConv明确只为length=34、64、88构造out_net。以34配置为例，卷积时间长度依次为34→32→30→14→12，head输入12×base；直接给60帧则是60→58→56→27→25，不能进入同一12×base线性层。把n_poses改60也不会构造对应out_net。这是源码卷积规格的人工形状推导，没有实例化模块或运行合成前向。

因此不能把60帧静默裁成首34帧、把尾26帧丢弃、补4帧冒充64，或把重叠34片段当作独立样本。某个显式有限支持的特征诊断并非原则上不可能，但须另有合格的切分、覆盖/舍弃声明与对照；它不能替代当前完整60帧质量保护。本轮不发行这种短面板。

`HalfEmbeddingNet.forward:202–204`调用pose_encoder而不启用variational_encoding；源码此分支返回mu，不抽reparameterization噪声。这提供**可能的确定性特征入口**，却不认证未加载权重、BN running state或运行flags。所有BN必须处于明确固定eval状态；不把构造函数/名字当作已完成数值重放。

config中的vae_length=300在此源码是feature_length/base，并不是片段长300帧；文件名中的300也不能独立证明训练epoch或来源。若每轨当前十例只各提一个300维特征，则样本协方差秩至多9；同来源双seed、共享GT及重叠切片还带来依赖。奇异协方差**不等于Fréchet公式必无定义**，但少样本距离不能据此取得稳定协调排序或独立确认；不自动加样本、改cov正则/阈值，或把三模型特征混成一个扩大样本池。

## 配对负控制的准入判决

H_existing_qualified_path在**本次已审查绑定**下为false，结论为NOT_ADMITTED。无需加载候选权重做“看看能否跑通”：默认入口单模态这一点已有直接源码反证；其余候选又没有完整joint192权重、统计/数据划分与全支持的来源证书。CPU语法或shape通路成功也不能补齐这些科学语义。

解除条件是一份实际已有joint编码器的可追溯证据包：联合输入/布局、参数及权重SHA、训练配置/数据划分、归一化绑定、确定性特征状态、当前合法完整片段支持与统计解释。找到这种直接材料前，不重复目录轮询、读大权重猜内部shape、不借其它数据集编码器或训练新AE。**即使解除资格阻断，也只允许另审配对敏感性诊断，不自动成为协调质量认证或研究预算。**

[v52](2026-11-09-c010-results-discussion-draft-v52.md)的原配对/整对换序sham/E跨seed重配仍只是待验证概念。分模态均值不变不保证逐seed成本/严格门不变；不得伪造capture/noise身份送旧Q，也不能把重配先验标成“错误协调”。本轮没有重配、特征、FMD、GT/动作读取或新用户研究。[一次闭包判决](../../logs/c010_joint_FMD_eligibility_JSON_20261109_v1/admission_verdict.json)。

## 本轮减少的未知及保持

减少的具体不确定性是：**192维生成配置、通用AE类和非空bin，均不足以证明当前已有联合FMD路径；默认BEAT构建器实际只看141维，且完整60帧不能直接接34帧head。** 权重训练来源、joint特征是否对配对敏感、实际自然度/协调和FM主要根因仍未知。拒绝的是当前路线的资格，不是新模型质量试验结果。

原I/AT各755更新、原完整九项、v5三比较REGRESSION_STOP及1115/1039/1268成本退化、共享接收器六比较17340成本/30核心、全部收益/退化/来源例外和H_P_DEFICIT_ONLY=false保持。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN、IO11/observer UNKNOWN、32MiB与旧连续180s NOT_CERTIFIED、helper创建身份NOT_RECORDED、raw null和未知计数不回填。v41/v45及旧候选/STOP/claim/SHA不改变。

本轮源码/目录metadata/文档与人工形状分析在本机完成；模型、权重body/数组/GT、随机抽样、数值研究、评分、VJP、更新、生成、SSH与新实验预算均0。分析总起点NOT_INSTRUMENTED；发布另计时，没有用旧余额或报虚构准备/传输耗时。不修改默认推理、用户代码，不提交推送Git、不操作其它服务器。

## 去重后的唯一下一步：新方法的因果自由度筛查

本轮还排重了一个拟议的jerk误差球/5%收益可行性问题：[11月7日必要界](2026-11-07-c010-jerk-cost-necessary-bound.md)早已完成，20项允许零jerk、未取得门冲突证书，并明确停止扩约束扫描；**不因它仍有限就重算或扩算力**。已完成I/AT能量分解也只引用，不重新读取2160单元。

转向一个尚未在工作台命中的具体方法候选：[High-Order Flow Matching原始论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/4163873c9ad623a87989d0a6eefe9442-Paper-Conference.pdf)。本轮只通过原始论文搜索入口识别候选，**没有核验其正文定理或采纳效果主张**。唯一下一单元是一次完整原始方法筛查：它是否能在不混淆生成时钟导数与动画帧jerk、不借未认证老师或未来GT、明确保留原源/端点law与九项代价的前提下，提供非重复的真实时序/幅度纠错依据，还是仅改变生成时钟、增广状态或采样效率？

先查原文/代码与既有记录，逐式追踪增广状态、初始law、条件可见性、监督标签、边缘化/梯度等价条件以及实际训练/推理/存储/NFE成本。不能把higher-order一词当成动作更平滑的证据，不能把附加速度/高阶状态当作推理可得的免费输入。交付一个可证伪且能区分原方案的候选对照，或给出完整淘汰理由；不做新的Gaussian toy、不重开solver加步、gain/归一化、反向边、旧teacher/critic或补训队列。只读原文与源码、人工推导，0模型/数组/远端研究/新预算；没有成熟方案时主动筛选新假说，不以当前FMD不准入停止研究。[唯一后续](../../logs/c010_joint_FMD_eligibility_JSON_20261109_v1/next_single_unit.json)。
