# 原四窗来源的double网络CFM与CUDA边界短预检

R-2026-10-14-009 / E-277 / D-227，2026-10-14。本轮实际GPU执行通过，作者CPU自检完成；非独立审查。没有优化器对象/更新、长训、sealed输出读取或默认推理/训练精度变更；原完整四窗加权门0/2，质量NOT_EVALUATED。

## 真实网络和原输入

原Scott source0/seed144123两个原case的active窗口分别0..3和1..4，分别组成真实4×34×192 CFM批次。两组是重叠的同一训练来源，不是8个独立训练样本。直接原E9 UniDiffuser全联合网络及DDPMTrainer_beat.forward/backward_G，9个实际启用损失项与真实sem/统计字段完整保留，不使用模拟网络回调。

真实模型/参数为float64；原trainer输入、标签、前缀增强、CFM噪声/连续时间工厂保持float32原值，实际速度入口无损cast Double。三个原无梯度时间特征仍按原float32公式计算，仅在真实Linear入口无损提升double。没有将本结果描述为所有算子或标签全部Double的另一套CFM。

CFM继续使用原训练配置的混合GT前缀政策：frames20、unconditional_probability0.2、context_noise_std0.02。实际两批mask都为[20,0,0,20]。case名称cold/self_history仅确定原active窗口集合，**没有强制CFM全部为空前缀或用生成历史替代训练GT**。

## 实际全参数和状态结果

| 原case窗口 | 完整损失 | 主预测损失 | 普通/重算552参数 | 全156,042,224坐标最大差 |
|---|---:|---:|---|---:|
| 0..3 | 343.622171633366 | 286.6181282949799 | 全部逐位一致 | 0 |
| 1..4 | 378.9636142886376 | 322.12033879827175 | 全部逐位一致 | 0 |

每个实际worker执行普通1次+checkpoint初始1次+完整重放1次，共3个真实联合/音频/表情/手势字段调用，合计6次。全部9项损失、完整预测/target/连续时间/前缀均逐位对应；原始主损失全坐标CPU重新计算通过，全部项的记录之和与完整损失一致。

使用E265已验证的public torch.func.functional_call，在真实重放时使用独立起始buffer。两条路径主模型的两个BN counter均只更新1次，所有主buffer值相同；每对完成后buffer全部恢复。实际完整Double state hash前后相同，回原dtype的全encoder内容为原E9；原模块模式、开关和进入时CPU/CUDA RNG恢复，参数.grad始终None。

## CUDA随机与历史边界

两个实际GPU worker各执行5个原seed的采样器精确AST前段，停止于速度定义前，另调用真实make_prefix_inpaint和normalize_prefix_condition。第0窗真实Float32空前缀、后4窗真实银行Double历史加可表示残差，均保持原Float32两次实际抽样的全部值和CPU/CUDA随机状态；img抽样后Double提升，known噪声仍Float32。

原空mask保持，Double历史规范化前后原值保持，后4窗源10:30共3840历史坐标导数均1、其他0。这是CUDA工厂/生产helper合同实测；它不单独证明真实四窗新轨迹的完整history梯度或最终组合门。

## 作者复核和资源

导出70个实际原始数组。每个552参数按预定均匀8坐标保留普通/重算真实原值，两例共17,664个Double参数梯度值，CPU逐值配对复核全部通过。完整156M参数图在线比较完成，但未导出/独立全量重算；作者自检不能称独立全图审查。真实辅助损失由原trainer计算，CPU复核记录及求和，未声称独立重算全部辅助项。

两个worker总父耗时52.641秒，所属树RSS峰值4,079,284,224字节，CUDA allocated峰值2,638,934,528、reserved峰值2,921,332,736字节。固定owner600/每worker180/watchdog205秒及6GiB RSS/CUDA、32MiB输出上限保持。原Popen句柄物理关闭，Job空且关闭；CPU原PID/birth复核确认两个原worker已不运行。普通固定先运行的时序不能作重算加速证据。

复核保留两项作者错误：首版CPU auditor未去掉material行role字段；r2使用了trainer的fallback24标签，而原绑定config实际是20。原GPU一直按真实config执行，未修改数据、未重复GPU。冻结协议中的24文字标签不准确，已在[限定作者复核](../../logs/e277_original_double_cfm_preflight_20261014/author_review_v1.json)明确更正；不将原协议标签当通过证据，原失败记录保留。

## 转新轨迹的完整四窗成本

新增[完整实时目标诊断核心](../../assets/diagnostic_live_rollout64_v1.py)，将精度边界同时接入原stage0普通/原__wrapped__可微采样路径，保留原生成历史梯度及真实完整60/40+20目标函数。生产源码不改。短预检通过之后，新发布一个有界成本方案：**只做原cold四窗800普通+800checkpoint初始+800联合反向=2400调用**，在新60帧生成轨迹上实时计算8项损失、固定0.125工程系数，仅1次全参数VJP。没有用存档cotangent替代损失，也不称9分项参考门完成。

E275线性投影约318.24秒，新边界/完整目标开销仍须实测；固定owner600、worker480、watchdog505秒/6GiB RSS与CUDA/32MiB输出。先实测完整图再审核原9VJP/8800调用预算，不自动扩大为两例约40分钟。见[完整冷例成本设计](../../logs/e277_original_double_cfm_preflight_20261014/next_live_cold_cost_design_v1.json)。

证据：[冻结协议](../../logs/e277_original_double_cfm_preflight_20261014/protocol_v1.json)、[真实GPU结果与资源](../../logs/e277_original_double_cfm_preflight_20261014/actual_outcome_v1.json)、[作者复核及标签更正](../../logs/e277_original_double_cfm_preflight_20261014/author_review_v1.json)、[实际执行器](../../assets/probe_e277_original_double_cfm_preflight_v1.py)。
