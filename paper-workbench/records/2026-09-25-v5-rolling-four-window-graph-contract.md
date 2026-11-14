# R-2026-09-25-027：四窗真实滚动生成的梯度与历史契约

## 零更新检查范围（运行前冻结）

E-047只证明8条train链可组成40个60帧GT单位；本轮确认**现有推理/训练代码是否已能把四窗真实滚动输出变成跨窗可微监督**，不运行模型、验证样本、采样或优化器，不改变模型/默认值。静态读取真实v5 E4 checkpoint绑定的20已知+10提交+4前视、RK4/50配置及以下实际入口：`make_prefix_inpaint`、`generate_batch`、FM采样、`forward`/`training_losses`和顺序推理。用合成34帧四窗张量验证下一窗前缀确实取上一窗`[10:30]`，不复制`[30:34]`前视；分别检查帮助函数是否保留自动求导路径及生产采样/训练路径在哪里切断。成功只允许记录“可继续设计”，不能说已有可训练60帧频谱目标。

分清两种初窗：①已有GT 20帧前缀的条件续写，用于局部训练/诊断；②完全自由的实际长序列首窗。②不可被①无说明地代替。跨窗目标只评分四个10帧提交与对应GT；每窗4帧前视不进入输出或下一窗条件。审计音频条件必须使用现有每窗Mel与插值HuBERT，不把R-025的原始HuBERT直接拼成60帧输入。R-016一次性确认链保持封存。

预定判据：若现有滚动采样由`no_grad`/`detach`阻断，则**不放行**所谓“直接加四窗频谱损失”的实现或训练；必须先明确可微采样/截断反传与它同真实采样的差异、显存/耗时预算，再另行预注册小预算闭环。RK4/50理论前向次数仅作复杂度下界，不伪装成实测峰值显存。

## 结果

真实v5 E4 checkpoint哈希沿用R-026绑定`7b10c93c…`，本轮再次只读核对配置：`n_poses=34`、`stride=10`、`fm_prefix_frames=20`、`fm_future_lookahead_frames=4`、`fm_solver=rk4`、`fm_sample_steps=50`、`net_dim_pose=192`、8层/隐维512；`fm_transition_blend=0`、旋转限速/平滑均0。checkpoint里的`overlap_len=0`是**训练模式**配置，不是“顺序推理没有前缀”的证据；`runner.py`在`auto_overlap=true`且顺序模式时解析为`34−10−4=20`，并由`validate_beat_prefix_options`要求一致。当前训练的首窗无条件概率0.2，实际顺序自由首窗`fix_very_first=false`；若用四窗GT单位首20帧当已知起点，只能代表条件续写，不能冒充自由首窗。

合成张量回归确认`make_prefix_inpaint`从上一窗34帧的`[10:30]`取20帧下一窗前缀，`[30:34]`前视没有进入；帮助函数本身保留前一窗`[10:30]`的梯度，前视梯度为0。连续链中每窗（包括四窗单位的第四窗）只取`[20:30]`的10帧提交；`inference_commit_end(..., final=true)`会放出30帧，**不能**把四窗审计单位误设为整段终窗。合成回归4项通过，另有E-047两项连续性回归通过。

现有真实滚动**没有**可微四窗计算图：`FlowMatching.sample`与`sample_with_inpaint`均由`@torch.no_grad()`包裹；`DDPMTrainer_beat`顺序测试入口又将`previous_sequential_output`显式`.detach()`。训练`forward`处理独立34帧GT窗口并将`motions`断开；`training_losses`把已知前缀替换为`condition['gt'].detach()`，物理导数损失的`anchor_known_prefix`也对已知值`.detach()`。这些不会否定“另写可微采样器后，主FM项可能经模型上下文回传梯度”；只是**当前入口根本没有四窗真实生成结果的跨窗梯度**。已存档E-020的历史是冻结教师预生成，也不等于在线自身滚动可微训练。

RK4/50理论上每窗`50×4=200`次速度场评估，四窗`800`次；若完整保留跨窗ODE图，其计算/激活成本显著高于当前每窗单时间点FM训练前向。此为调用次数推算，**没有实测峰值显存或训练速度**；本机只读查询为RTX 4070 SUPER，12,282 MiB总显存、当时10,600 MiB空闲，不能据此放行四窗反传。按预定判据，**阻断直接加四窗频谱损失或启动64步及更长训练**。下一步若仍研究根本训练机制，应先把全图反传、截断反传、离线历史三者的信息流和目标差异列为互斥方案，做不改模型的预算/梯度可达性设计，再决定是否值得实现小预算smoke；不消耗R-016确认链。

代码证据：[窗口拼接](../../utils/window_stitching.py)、[采样器](../../models/flow_matching.py)、[训练/推理入口](../../trainers/ddpm_beat_trainer.py)、[前缀与导数支持](../../utils/prefix_conditioning.py)、[合成回归](../../tests/regression/rolling_four_window_graph_checks.py)。本轮`validation_rows_read=0`、`model_forward_calls=0`、`training_updates=0`、权重/默认值未改。静态代码与合成检查不构成性能或质量验证。
