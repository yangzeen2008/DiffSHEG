# 新生成完整冷启动四窗的实时目标与反向成本

R-2026-10-14-010 / E-278 / D-228，2026-10-14。真实GPU执行与作者CPU复核通过；非独立审查。原完整float32组合门0/2保持，质量NOT_EVALUATED，无优化器对象/更新、训练或默认精度变更。

**已完成原冷启动四活动窗的新轨迹、完整实时8损失和一次全参数联合反向。** 原存档固定方向排查已结束，本轮没有使用存档cotangent代替实时损失。尚未执行8份分项参数参考，也未执行新self_history完整轨迹，不能据此把原组合梯度准入改为通过。

## 原四窗合同实际接通

原Scott26/source0/seed144123，实际窗口0..3；原mel/HuBERT、speaker零基1及E9全联合网络，RK4/50、20历史/10新提交/4右lookahead，原seed+物理窗口索引。第一窗提交0:30，后3窗各提交20:30，得到真实新1×60×192轨迹，真实GT为原银行0:60。没有缩短、填充或重复成合法shape。

新增诊断核心同时接入原stage0普通和__wrapped__可微路径：真实随机工厂仍Float32，img抽样后提升Double以保留normalize前的历史原值，known噪声Float32；实际Double模型、原Float32时间特征值的Linear桥接保持。后3窗prefix_history均Double且连接前一真实生成图，初始为空且图外。保留真实生产sampler/模型/目标公式和默认精度。

当前首30帧还逐字节重现E275原Double单窗输出；见[对应核验](../../logs/e278_live_cold_four_window_cost_20261014/first_window_identity_review_v1.json)。这只证明该起始输出对应，不将新的完整Double单位与旧float32数值对象等同。

## 完整前向与一次实时反向

普通/checkpoint完整60帧输出逐位相同，8个实际标量逐位相同。原compute_rollout_objectives在新轨迹与真实目标上实时计算，dt1/15、amplitude block10，完整/缝/内部支持保持。联合标量仍按原顺序0.125工程系数组合，值61,033.439248439325。

| 实际阶段 | 真实联合/音频/表情/手势调用各 | 同步耗时 | CUDA allocated峰值 |
|---|---:|---:|---:|
| 普通完整四窗 | 800 | 37.350秒 | 1,317,866,496字节 |
| checkpoint初始完整四窗 | 800 | 52.346秒 | 1,360,002,560字节 |
| 一次联合全参数反向 | 800 | 85.225秒 | 2,755,888,128字节 |

全部552参数/156,042,224坐标的实际联合梯度有限、连接且非零，总L2为1,834,030.6521097915。这里只核有限性、覆盖和成本，没有与8份分项参考比较；不由梯度规模选择lambda、训练频率或质量阈值。实际2400个原时间点完整记录，反向按原800时间点反序重放，三个原时间特征值及计数保持。

完整Double参数/缓冲区hash前后一致，回原dtype全encoder hash保持原E9；模块模式/开关、进入时CPU/CUDA RNG恢复，所有参数.grad仍None。未构造Adam。

## CPU复核和资源

7个真实原始数组包含普通/重算全60帧、全部真实GT、完整三阶段时间线和4416个实际Double参数梯度固定样本。CPU调用原完整目标函数，从新60帧输出与真GT重新计算全部8项标量，GPU/CPU最大差5.820766091e-11；全支持端点/计数一致。这是跨设备标量复核，描述检查atol1e-6/rtol1e-10，不能当参数梯度等价门。

552命名指标行、全部坐标数/有限性/零和范数汇总及固定样本复核完成。完整156M参数图未导出或独立重算；没有用4416样本替代全量参数等价证明。

父耗时195.062秒（约3分15秒），所属树RSS峰值3,954,782,208字节，CUDA reserved峰值2,887,778,304字节。固定owner600/worker480/watchdog505秒、6GiB RSS/CUDA、32MiB输出；实际未接近截止。原Popen物理关闭，Job空且关闭，作者CPU原PID/birth核实worker已不运行。所有旧协议/输出/正式论文正文保持。

## 下一项有实际成本依据

下一项为同一原cold完整60帧、实时损失的联合1+分项8全参数VJP参考，原同序0.125，CPUdouble流式alpha-add，保留原atol1e-6/rtol1e-4。全部重新构建新生成轨迹及真实损失，不替换为旧seed。8800字段调用；按本次实际三个阶段及父开销投影约876.86秒（14.6分钟），不是9VJP实测。

两份CPUdouble图2,496,675,584字节，加本轮保守RSS峰值合计6,451,457,792字节，超过原6GiB上限。因此下一方案提出8GiB所属树RSS、保持6GiB CUDA、32MiB输出和16GiB可用主机内存预检；CPU可用内存实测约19.3GB，未来启动前仍需重新核实。建议owner1200/worker1080/watchdog1105秒，禁止延长截止或自动retry。**该完整9VJP执行器及预算尚未签发或运行**；self-history独立后续，不自动扩大两例运行。

证据：[实际终态/成本/资源](../../logs/e278_live_cold_four_window_cost_20261014/actual_outcome_v1.json)、[CPU原完整目标复核](../../logs/e278_live_cold_four_window_cost_20261014/author_review_v1.json)、[冻结执行协议](../../logs/e278_live_cold_four_window_cost_20261014/protocol_v1.json)、[下一完整参数参考设计](../../logs/e278_live_cold_four_window_cost_20261014/next_cold_full_weighted_reference_design_v1.json)、[完整诊断核心](../../assets/diagnostic_live_rollout64_v1.py)、[实际执行器](../../assets/probe_e278_live_cold_four_window_cost_v1.py)。
