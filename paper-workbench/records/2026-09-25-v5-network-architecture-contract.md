# R-2026-09-25-078：v5-A联合速度网络结构图源码绑定

## 本轮范围

按[归档配置](../../checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json)、[模型构造入口](../../runner.py#L151)、[联合前向](../../models/transformer.py#L610)和[FM采样调用](../../models/flow_matching.py)补[图3-1 Mermaid 图源](../../article/figures/v5_a_joint_velocity_architecture.mmd)及[第三章3.6节](../../article/thesis_draft.md#36-联合速度网络的结构与条件路径)。本轮只读代码与归档配置，未实例化模型、加载checkpoint、跑采样、训练或改默认。图源是待正式排版的**结构草图**，不能冒充已导出的论文图。

## 可追溯维度与执行顺序

| 节点 | 当前v5-A配置/前向 | 证据 |
|---|---|---|
| 联合窗 | 34帧 × 192维；按141维手势/51维表情拆分 | `net_dim_pose=192`、`split_pos=141`、`expression_dim=51`；`UniDiffuser._forward_impl` |
| 共享音频 | 128维逐帧音频特征经单层共享时序编码仍为128维，拼接后256维 | `audio_dim=128`、`UniDiffuser.encoder_aud`与前向拼接 |
| 预训练音频旁路 | 当前`addHubert=true`、`encode_hubert=true`；1024维特征经卷积模块到128维，作为两个动作分支的附加条件 | `MotionTransformer.hubert_encoder`与`add_cond_new` |
| 两个动作分支 | 表情输入/输出51维、手势141维；两套独立`MotionTransformer`，各512隐层、8时序块、8头；音频条件投影256维 | `runner.build_models`、`UniDiffuser.__init__`、`MotionTransformer.__init__` |
| 身份/时间 | 30维说话人输入与时间嵌入分别进入2048维条件；各分支内部使用自己的映射 | `style_dim=30`、`time_embed_dim=latent_dim*4`、`pid_embed`/`time_embed` |
| 前缀 | 已知20帧的值与显式mask由两个分支各自嵌入；无前缀样本mask为空 | `fm_prefix_condition=true`、`fm_prefix_frames=20`、`prefix_context_embed` |
| 表情到手势 | 每次场求值先得`v_E`，再构造`detach(e_tau−tau·v_E)`；已知区以供应表情值替换，作为手势额外51维条件；最后拼`[v_G,v_E]` | `fm_expression_condition=x0`、`UniDiffuser._forward_impl` |

当前`model_base=transformer_encoder`且`cond_projection=mlp_includeX`，条件与动作隐藏状态在时序块内拼接后投影；`unidiffuser=true`下不是独立的跨注意力解码器。两个动作主干并**不共享参数**，共享的是前置音频条件编码；`detach`切断手势条件路径对表情估计分支的反传，不宣称切断共享音频编码的所有跨任务梯度。一次`UniDiffuser`前向包含两个先后分支；RK4/50的每窗200次是**联合模型前向**次数，不是表情和手势各自完整迭代200次的两条串行ODE。

## 写作边界与下一步

图3-1只标当前五轮试训轴角主体的张量尺寸，不用作6D检查点或旧FM_v6的结构凭证。正式论文图需导出可打印矢量版本、检查字体/箭头及图注；目前Mermaid源尚未视觉审查。C-010的“单向联合FM”只能是候选结构差异，仍需同条件消融与系统查新。[长训练准入](2026-09-25-v5-training-admission-roadmap.md)继续NO-GO。
