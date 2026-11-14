# 原完整冷启动两条重新构建路径与梯度排查阶段收尾

R-2026-10-14-016 / E-284 / D-234，2026-10-14。**真实原cold60的两fresh路径完成，三个方向全552参数/156,042,224坐标原容差超差0。结合E283，所选cold/self两种单位2/2完成高精度完整两分支诊断。** 同片同seed两单位不是两个独立质量样本；GPU计算与CPU作者复核完成，非独立全图审查。旧Float32门0/2、质量NOT_EVALUATED、训练NO_GO保持，无优化器或参数更新、sealed读取、长训练及默认精度变化。

## 实际两条路径

原Scott26/source0/seed144123，E9完整联合网络、原mel/HuBERT/真实sem/speaker零基1。两条路径分别从同一B0和运行状态开始，实际原4窗active0..3 train-mode CFM九项目标/epoch9/seed1144123；全部B1记录、训练图消耗释放后由原isolated_model_state恢复B0及Python/NumPy/CPU/CUDA RNG和模式，再各自建立全新的eval冷启动图。两次CFM完整156M梯度逐字节相同后复用一份CPU原梯度地图，第二次实际CFM反向没有省略。

每条eval图实际cold_start，无warm或独立入口历史，第一窗提交0:30，之后三窗各提交20:30，共60新帧；GT为原bank0的0:60。原34帧窗/50步RK4、known第一窗0后3窗20，后3窗生成历史全梯度。三初始前向各800调用，组合与参考全有梯度；九次rollout反向各800，known反向顺序600×20+200×0，历史梯度600 true+200 false。原Float32标签/噪声/时间工厂与特征值保持，Double诊断适配器保持历史精度，不改变生产默认。

组合路径0.125加权8实时loss的一次VJP；参考路径独立新图执行8次原未加权loss VJP，CPU Double同序累加，两条分别original+weighted合成total。固定0.125是原工程系数，不能由范数或余弦选新lambda/频率/质量阈值。实际cold的三个完整提交字节一致，8标量一致；组合完整weighted digest复现E279。此前没有完整cold original或total归档digest，本轮仅证明两次新original完整逐位一致，不宣称复现不存在的旧地图。

## 三个全参数比较

固定atol1e-6/rtol1e-4，以reference绝对值为参照，每方向552张量/156,042,224坐标，None拓扑差异0。

| 方向 | 超差坐标 / 张量 | 数值不同坐标 | 最大绝对差 | 差量L2 | 相对差量L2 |
|---|---:|---:|---:|---:|---:|
| original_total | 0 / 0 | 0 | 0 | 0 | 0 |
| rollout_weighted | 0 / 0 | 148,520,302 | 4.36557456851e-11 | 1.8455299738e-09 | 1.00626997246e-15 |
| total | 0 / 0 | 148,492,217 | 4.36557456851e-11 | 1.84553724894e-09 | 1.00621712185e-15 |

original方向逐位一致，weighted/total为容差等价。余弦接近1只作描述，浮点汇总不当数学精确值或质量证据。

## 作者CPU复核与证据边界

全部106真实原数组、61,824梯度样本值及1656参数指标完成作者复核。CPU同序重建8分项的weighted参考样本及两份total，样本超差0；全部B0/两B1完整buffer hash和BN增量原值重建一致，两个CFM主损失由原字段重算，九项标量与E277原值一致，其余八个CFM公式未独立重算。真实完整cold60的八目标CPU重算最大标量差5.82076609135e-11。

完整combined weighted文件准确1,248,337,792字节，CPU读全部156M值，重建每参数SHA、名字/shape/内容digest、全部非零计数/范数及固定样本；最大L2复算差0。**完整original/referenceaux/两个total未导出或在CPU独立重算，三个全坐标门属于worker计算与作者复核，非独立全图证明。**

## 固定资源与实际成本

800 ordinary+combined(1CFM+800forward+800back)+reference(1CFM+800forward+8×800back)=9602联合/音频/表情/手势及三个实际timefeature调用各，14阶段/11参数VJP。九个rollout反向合计781.326秒；owner实际1009.188秒（16.82分钟），包括模型载入、完整地图读写哈希和退出，不能当训练步吞吐。

所属树RSS峰7,437,750,272字节（6.927GiB），CUDA allocated峰2,771,774,976、reserved峰2,954,887,168字节。启动前16GiB host/8GiB GPU/8GiB disk可用预检通过；固定1200/1080/1105秒新QPC预算、8GiB RSS/6GiB CUDA/32MiB元数据和原值/1.5GiB完整地图，运行未续期或自动重试。原900时钟保持。

完整参数/buffer hash前后保持，Double回原dtype复现E9 encoder，所有模式/开关/batchsize/RNG恢复、parameter.grad一直None。原Popen物理句柄关闭、Job空且关闭、worker原PID/birth已不运行。冻结材料、E283/E279/E277旧证据与失败原件保持，正式论文草稿88504字节/SHA35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a保持。

## 论文关系与停止扩展

论文研究的是语音驱动表情与手势的连续性及生成成本。当前v5-A时序目标只监督单次干净状态估计，候选完整rollout目标才直接覆盖自由生成及接缝；本轮证明这一候选在所选两单位的高精度原训练/推理状态切换下能正确计算和复核。它是后续质量实验可信执行的前提，不是方法创新、动作质量提高或效率优势。

**本轮关闭所选完整两fresh路径的梯度排查阶段，不自动衍生另一批等价门或异常模拟。** 下项回到可评审的研究对照：先明确训练候选精度及旧Float32失败处置，再冻结一项具体完整rollout改动与配对baseline的短试训预算，之后联合评估姿态、缝/段内连续性、幅度、左右手指、表情、随机响应及实际成本。精度候选、训练权重的科学价值、实际训练资源可行性与质量均尚未解决；本轮只交付CPU路线设计，无新候选训练授权或执行。不能把11VJP参考成本当普通训练成本，不能据低jerk晋升少动模型，不能把这些已见片或重叠窗当独立留出。

证据：[冻结协议](../../logs/e284_original_two_fresh_branch_cold_reference_20261014/protocol_v1.json)、[实测与资源](../../logs/e284_original_two_fresh_branch_cold_reference_20261014/actual_outcome_v1.json)、[作者CPU复核](../../logs/e284_original_two_fresh_branch_cold_reference_20261014/author_review_v1.json)、[完整组合梯度](../../logs/e284_original_two_fresh_branch_cold_reference_20261014/weighted_combined_gradient_full.bin)、[106原数组](../../logs/e284_original_two_fresh_branch_cold_reference_20261014/raw_two_fresh_branch_cold_reference_v1.npz)、[两单位阶段闭环](../../logs/e284_original_two_fresh_branch_cold_reference_20261014/selected_units_stage_closure_v1.json)、[回到论文问题的CPU后续设计](../../logs/e284_original_two_fresh_branch_cold_reference_20261014/research_transition_plan_v1.json)、[E283自身历史](2026-10-14-original-two-fresh-branch-self-history-reference.md)。
