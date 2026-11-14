# R-2026-09-25-065：v5 正式训练边界时序监督的帧支持核对

## 目标与源码绑定

E-087 在 E-086 入口几何张力后，检查当前 v5 `20 已知 + 10 提交 + 4 前视`训练是否意外把边界导数 mask 掉。读取当前本地 v5 `local_config.json`：`fm_prefix_frames=20`、`fm_future_lookahead_frames=4`、`fm_prefix_context_noise_std=.02`、无前缀概率`.20`、`vel/acc/jerk=1000/500/100`、边界半径`2`与权重`4`、自由尾权重`2`、手臂/小臂权重`4/6`；这是**当前本地配置**，不代表任何远端服务器仍同参。源码路径为 [trainer](../../trainers/ddpm_beat_trainer.py)、[前缀掩码](../../utils/prefix_conditioning.py)、[帧权重](../../utils/temporal_training.py)、[FM](../../models/flow_matching.py)。

`future_derivative_mask` 只在导数终点为自由帧时计入，因此已知20帧条件下速度/加速度/jerk的首个受监督导数下标分别为`19/18/17`，**都跨过19→20的真实边界**。三种阶数各有14个可训练自由终点（10提交+4前视）；`anchor_known_prefix` 在计算时序导数前用供应的已知条件锚定历史，旧测试已经覆盖已知区无预测梯度。当前权重函数对每种阶数的首三个自由终点分别给`8`，余下11个给`2`，权重和`46`，前三个占`24/46=52.17%`的该阶帧权重。当前代码确实把边界和自由区纳入损失，**没有发现“mask 漏掉边界”或“边界权重落错帧”的实现错误**。

新加的[轻量回归测试](../../tests/regression/v5_temporal_support_checks.py)直接从正式 `temporal_training.py` AST 提取原函数体，避免 `datasets/__init__.py` 在导入时初始化完整数据栈；同时直接调用真实 `future_derivative_mask`。`python -m unittest tests.regression.v5_temporal_support_checks`：`1 test, OK`；`py_compile`通过。最初把测试加在重模块 `motion_repair_checks.py` 的入口超过一分钟无输出，已中断并移走新测试，**不计通过**；该原文件保持原测试内容。没有运行整个重型回归套件或真实模型梯度，因此该测试只证明帧支持/权重函数契约。

## 解释边界与决定

正式 FM 单窗训练在 GT/`.02`独立扰动 GT 历史上监督 `x0`/时序；不提供 E-082 所见的结构性滚动生成历史。训练器的 x0 时序项由单次随机 FM 时间的 `pred_x0=xt−t·v_pred` 形成，而不是沿 RK4/50 自由生成的多窗轨迹；E-070/073/075 已分别限定这两者的损失/梯度口径。联动表情时序使用相同自由终点 mask，但 `_joint_expression_temporal_loss` 的 `weighted_frames=False`，没有手势专属的边界/手臂帧权重；这是现有设计差异，不能仅凭静态检查认定是 bug 或直接加权。

因此**不改 mask、权重或训练参数，也不开训练**。继续根因工作须针对单次 GT 条件监督与自由滚动生成的分布/目标差异提出独立机制，并守住 E-086 几何取舍、E-074 双模态保真及 E-066/069 成本门槛。当前 v5 E4/checkpoint、R-016/017/052 独立验证及推理默认均未改变。
