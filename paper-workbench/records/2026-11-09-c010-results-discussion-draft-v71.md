# C-010 结果与讨论 v71：冻结FM没有结构级Mel增益不变保证，G同时存在直接音频与E条件值路径

2026-11-09，完成[v70](2026-11-09-c010-results-discussion-draft-v70.md)冻结的FM尺度路径审查。**H_ARCHITECTURE_GUARANTEES_MEL_GAIN_INVARIANCE=false：同一已绑定配置允许完整E或G速度输出随Mel常数缩放改变。** 证明覆盖共享编码、混合LayerNorm/MLP、残差和最终读出，不是仅见一层Linear后的猜测。已训练E9是否实际响应、方向/量级、段内抖动/幅度或联合质量仍未测。

这是原结构上的可表达性反证与源码识别结果。没有读权重/动作/特征数组，没有构造或执行模型，没有数值前向/AD、训练、远端或新执行预算。不存在“本轮已测出E9增益敏感”的结论。

## 真实绑定与配置，不混用当前工作区

模型源码来自原source_snapshot.zip中的models/transformer.py，SHA 71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df；配置SHA 7cd435b6c3903920555a1782ee2eb7a920b1fab34c05a5b9460174cf95ef88f3。另按需提取runner.py，SHA 105793f4d816eb17bc185da669932673c7af103f27aa7ab819b19b485a769ed8，与E102冻结源表一致。没有把v63发现不同的当前Dataset/Trainer替换进去。

实际选择为transformer_encoder、mlp_includeX、cond_residual=true、classifier_free=false、Mel128、audio_latent_dim256、latent512、num_layers8、PE=pe_sinu、addHubert/encode_hubert=true、audio_norm/remove_audio=false；fm_expression_condition=x0、fm_prefix_condition=true。runner构造器传opt.num_layers与opt.PE，不能误用另一个n_layer=4，或假设位置编码是可学习且可随意置零。[配置/路径证书](../../logs/c010_frozen_fm_mel_gain_path_JSON_20261109_v1/config_and_path_certificate.json)、[factory/PE补充](../../logs/c010_frozen_fm_mel_gain_path_JSON_20261109_v1/factory_PE_supplement.json)。

## Mel到两分支的完整通路

令M为当前可见Mel，U_φ为共享audio encoder，A(M)=[M,U_φ(M)]：

| 冻结位置 | 路径及控制量 |
|---|---|
| trainer:1076起，Dataset原887–902 | 从aud_feat取Mel，pretrain_aud_feat另给HuBERT；raw waveform不是这个模型入口。 |
| UniDiffuser:754–759 | addHubert=true时共享encoder只接Mel与时间嵌入、空附加条件，随后明确拼回原M。共享编码不是唯一音频路径。 |
| MotionTransformer:522–546、598、602–603 | E/G各自编码固定HuBERT；audio_proj处理A，随后每层把h、投影音频及附加条件拼接，MLP先作跨拼接维度的LayerNorm，残差后最终Linear读出。 |
| UniDiffuser:778、799–809、822 | E先输出速度；自由区域重建c=X_E−τv_E，已知前缀替换为给定GT；G再同时读取A与c。τ是FM桥时间，不是音频帧时刻。 |

因此，固定HuBERT、人物、桥状态、prefix与外生随机量时，Mel缩放可沿M直通与U_φ(M)两路进入E/G；E输出改变还可能经自由表情条件c进入G。`detach`只阻断原图反传，不使重新前向的c值与M独立。后者已由旧v43确认，本轮仅用于新的输入干预，不重复计作detach发现或重开旧缺失链VJP路线。

LayerNorm对整个拼接向量操作，不仅缩放Mel块；混合了不随增益变化的motion/prefix/HuBERT等块。故“有LayerNorm”不足以推出这个局部缩放群被消除。是否实际学到忽略Mel，仍取决于具体参数。

## 覆盖最终输出的参数空间反例

以下只给出同一结构允许的有限参数赋值，**没有赋给任何真实模型或文件**。选一固定帧i*和相同输入桥/前缀，令每帧M只有第一bin为1，比较增益g=1与2。

1. 共享audio encoder的SA/FFN最终残差投影取零，使这两部分为恒等。当前cond_residual=true且xf=None时，条件块仍先执行x+x_ori，因此该见证的共享输出为2M，A(gM)=[gM,2gM]。后续只选择原Mel直通半块，不把这个构造误说成共享整块恒等，也不改变结构。
2. E的audio_proj只选择一个原Mel坐标，令输出为g·e_v；HuBERT编码取零。固定位置编码保持pe_sinu不变，选择joint_embed的固定bias抵消i*处PE并留一个参考坐标e_u，prefix embedding取零。于是i*处h=e_u，所有选择对两增益完全相同。
3. 第一层MLP的LayerNorm输入z_g，在固定参考坐标u为1、音频坐标v为g、其它坐标为0，维度d≥3。其方差为正。LayerNorm仿射取单位/零；第一Linear的一行选e_v−e_u，得到(g−1)/sqrt(Var(z_g)+ε_LN)。g=1时为0，g=2时严格正，即使ε_LN=0也成立。
4. SiLU把0映0、正值映正；第二Linear将这一标量送到h中另一个原为0的坐标j。cond_residual=true保留e_u。SA/FFN的残差输出取零，后续条件MLP输出取零，故该差异完整保留到最终self.out，再由它选择j输出某一E速度坐标。

这给出v_E(g=1)=0、v_E(g=2)>0的输出坐标。其它帧的PE不需要取消，因为本例所有时序残差支路为恒等、没有跨帧影响。参数均有限，不靠LayerNorm零方差、除零或桥时间τ=0。

G直接路径亦可给出同样见证：改令E读出恒零，使c固定；G的audio_proj/首层MLP/残差/读出采用上述构造，就在E条件不变时对Mel增益响应。这两个是结构能力的分别见证，不声称真实E/G同时采用它们。反之，输出读出权重全部为零等合法参数又可使增益完全不影响输出。因此源码本身既不能认证实际非零响应，也不能认证实际不变。[完整输出反例](../../logs/c010_frozen_fm_mel_gain_path_JSON_20261109_v1/full_readout_counterexample.json)。

## 可以识别的前向问题，和不能从detach得到的答案

写A_g=A(gM)、e_g=E(X_E,A_g,H,…)；K为固定已知区mask，P=1−K：

```text
c_g = K·GT_E + P·(X_E−τe_g)
v_G(g) = G(X_G,A_g,H,c_g,…)
```

在可微处，重新前向函数的导数包含：

```text
d v_G/dg = D_A G · dA_g/dg + D_c G · [−τP·de_g/dg]
dA_g/dg = [M, D_M U(gM)·M]
```

原detach图中的输入梯度不自动包含第二项；把它为零当作重新前向的数值不变，是错误识别。这里不运行AD，不修改detach，也不据此推断Adam更新或实际角jerk。

更直接的有限前向对照是定义Y_ij=G(A_gi,c_gj)，i,j∈{1,2}，固定其它输入和状态。原生总差Y_22−Y_11可按次序精确分为：

```text
(Y_21−Y_11) + (Y_22−Y_21)
```

第一差夹住基准c，第二差夹住新A。这是有顺序的受控差，不是唯一贡献比例。完整2×2还可报告交互Y_22−Y_21−Y_12+Y_11，避免把不同分解顺序当作相同归因。所有Y目前都是符号，未计算；反事实组合也未必在真实数据分布支持上。[识别边界](../../logs/c010_frozen_fm_mel_gain_path_JSON_20261109_v1/forward_mediation_identification.json)。

本轮干预只改Mel，HuBERT固定；真实波形增益可能联动Mel、HuBERT及预处理，因此不是同一个处理。某些音频能量本来可能有用，非零响应并不等于有害敏感度。单一桥点的速度/九项变化更不能当完整动作的自然度、协调或主因证书。

## 收益、未知和唯一下一

本轮收益是排除一个关于**原冻结FM结构**的充分保证，并把待测问题收敛为直接/经E条件的前向尺度响应。实际权重、真实输入和状态都未读取，不能报告任何收益/退化数值。0模型/AD/更新/动作/特征数组/远端/新预算；完整九项、姿态、幅度、表情、协调、自然度和全部实际代价仍未新测。

v63准备STOP、claim、候选和余额保持，不重启；不重跑音频可预测性E102、I/AT或六比较。I/AT各755、v5回退1115/1039/1268、17340成本/30核心、H_P_DEFICIT_ONLY=false及旧收益/退化/SHA/STOP/raw null/unknown均不改。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags与IO11/observer UNKNOWN、32MiB/原连续180秒NOT_CERTIFIED、旧helper创建身份NOT_RECORDED保持。

唯一下一为**ONE_MEL_GAIN_FORWARD_MEDIATION_BOUNDED_DIAGNOSTIC_DESIGN**：一次闭合设计，先排重并冻结一个最小、零更新的Mel-only前向尺度/条件夹持诊断；原九项、实际样本/桥/增益、对照及身份控制、调用与质量/成本口径、资源/独立预算/停止/恢复退出条件须在任何运行前齐全。明确新读取当前缓存的描述性估计对象，不把v64未知的历史payload身份补为已知；绑定实际执行的归档消费者，而非强求用户当前生产源码回退。只作完整准入或否决，不实现接口准备队列、不借旧余额或自动开训。[下一单元](../../logs/c010_frozen_fm_mel_gain_path_JSON_20261109_v1/next_single_unit.json)。

本轮减少了“原结构是否已消除Mel尺度”及“应如何区分两条前向路径”的不确定性；真实FM敏感度与全部联合质量仍未知。[证据与发布入口](../../logs/c010_frozen_fm_mel_gain_path_JSON_20261109_v1/final_state.json)。
