# 原完整自身历史两条重新构建路径的三方向全参数参考

R-2026-10-14-015 / E-283 / D-233，2026-10-14。**真实trainCFM/B1/释放图/B0/eval40+20两条重新构建路径完成，original_total、rollout_weighted、total三个方向各552参数/156,042,224坐标原容差超差0。** GPU执行与CPU作者复核完成，非独立审查。新Float64完整原两分支目前仅self_history通过，cold未执行；旧Float32门0/2仍保持，训练NO_GO、质量NOT_EVALUATED。无优化器/参数更新、长训练、sealed输出读取或默认精度改变。

## 两条实际重新构建的状态流程

原Scott26/source0/seed144123，E9全部联合网络与原mel/HuBERT/真实sem/speaker零基1。每条路径分别从同一B0和进入运行状态开始：实际原4窗train-mode CFM final_loss九项/epoch9/seed1144123，记录全部B1、消耗并释放训练图后，由原isolated_model_state恢复B0及Python/NumPy/CPU/CUDA RNG和模块模式，再建立新的eval-mode完整自身历史图。

两次原CFM的全部156M梯度逐字节一致，9项标量、实际known帧[20,0,0,20]、完整B1逐位一致；两BN计数各仅+1。第二次原梯度按参数与第一份全量比较，证明逐位一致后复用一份CPU原梯度地图以生成参考total，**没有跳过第二次实际CFM反向**。

每条eval图由实际模型warm物理窗0图外生成34帧，入口历史取warm10:30；active1..4各20:30提交40新帧，真GT30:70及独立20真历史GT10:30。原RK4/50/20历史/10提交/4lookahead与8实时目标保持，后3窗生成历史全梯度；没有填充、重复、缩短目标或用存档cotangent/旧轨迹图代替参考。

组合路径一次0.125加权rollout VJP；参考路径新图上分别执行8个原未加权loss VJP，按原顺序CPU Double alpha-add。两条路径均按original+auxiliary合成total，不声称一次共享CFM/rollout反向。诊断Double网络与算术、原Float32真实标签/噪声/时间工厂及时间特征值边界沿用已验证适配器，默认生产/训练精度未改。

## 三个完整参数门

每门使用原冻结atol1e-6/rtol1e-4，以reference绝对值为参照，覆盖全552张量/156,042,224坐标。

| 方向 | 超差坐标 / 张量 | 数值不同坐标 | 最大绝对差 | 差量L2 | 相对差量L2 |
|---|---:|---:|---:|---:|---:|
| original_total | 0 / 0 | 0 | 0 | 0 | 0 |
| rollout_weighted | 0 / 0 | 149,927,277 | 7.63975549489e-11 | 2.59019685205e-09 | 1.3437507059e-15 |
| total | 0 / 0 | 149,902,065 | 7.63975549489e-11 | 2.59021232826e-09 | 1.34370857373e-15 |

原训练方向逐位一致；滚动/total通过的是数值容差，并非逐位相等。三个方向None拓扑差异0；训练方向L2 3189.258991044086，滚动组合/参考L2 1927587.3424066056/1927587.3424066063，total组合/参考L2 1927659.2997084884/1927659.2997084889。total余弦汇总1.0000000000000002只是浮点舍入，不当数学精确余弦。0.125仅原工程系数，不由范数/余弦选择新lambda、频率、步数或质量门槛。

普通/组合/参考的全部40提交、34warm、20历史及8目标标量字节相同；组合的三个完整梯度内容digest精确复现E282。9个rollout反向全部800active重放、warm反向0；两fresh初始各200warm无梯度/800active有梯度，历史、known mask与时间点/三个实际时间特征全部按原合同保存核对。

## 内存预检拒绝与完整地图落盘

第一实现拟三份CPU完整Double地图、10GiB树RSS/20GiB主机free；实际主机32GiB、后续观测free约18.37GiB，20GiB预检拒绝。原源码/计划/拒绝记录保留；当时没有创建协议命名空间、所属Job、GPU worker或模型。后续--run因无协议直接退出，同样在descriptor/Job/GPU创建前。此前源码生成的Windows206命令长度拒绝也没有启动子进程或GPU，已改为分段写入。

r2采用独立新源码/协议与启动前固定预算：保留original和referenceaux两份CPU Double地图，组合weighted全部156M坐标写入一份私有完整二进制文件。文件准确1,248,337,792字节（约1.16GiB），每参数offset/shape/原字节SHA及完整文件SHA保存，并在读取前后复核；逐参数读回全部坐标比较，total按参数计算后释放。不是只存样本或削减精度。

r2实际16GiB主机free/8GiB树RSS预检通过，另8GiB磁盘free和独立1.5GiB完整梯度存储上限；原32MiB原始数组/元数据上限保持。两类输出预算明确区分，全部逐坐标/单位/容差/0.125/调用次数不变，未续期运行截止或盲重试GPU。**本轮仅一次实际GPU执行。**

## CPU作者复核范围

113实际原始数组包括三组完整前向/warm/history、两CFM字段/原时间特征、12条完整time与36条grad/prefix-grad/known轨迹、全部8个buffer的B0/两B1共24数组及14条梯度样本流。每552参数冻结均匀8点，4416坐标×14=61,824个实际Double梯度值。14流包括两original、两weighted、8原未加权分项、两total。

CPU从8份真实未加权样本同序0.125累加精确重建referenceaux，并分别由两路径original+weighted样本精确重建两个total；全部样本超差0。1656完整参数指标、三个全156M计数/差量/范数/越界汇总逐项重算一致。CPU真实40+20重算8目标，最大GPU/CPU差5.820766091e-11，原完整/缝/内部支持端点一致。

CPU由全部B0/两B1原数组重建完整buffer hash/变化，CFM主损失由完整字段重算，两次九项标量/总和和E277原值一致；另外8个CFM辅助公式未在CPU独立重算。完整组合weighted地图本轮已导出：CPU读取全部156M值，逐参数原SHA、全名字/shape/内容digest、全部非零计数/范数和固定样本独立重算，L2差0。**完整original/referenceaux/两个total地图未导出或在CPU独立重算；全部三个坐标比较是GPU worker计算与作者自检，非独立全图等价证明。**

## 实际成本和资源关闭

1000 ordinary+combined(1CFM+1000forward+800back)+reference(1CFM+1000forward+8×800back)=10202联合/音频/表情/手势字段调用各，14完整阶段、11参数VJP。三个前向分别47.570/62.313/62.356秒，两CFM阶段2.581/5.616秒（含收集、B1/B0及第二原梯度完整比较），9个rollout VJP合计765.088秒。owner 1021.500秒（17分1.5秒），包括模型加载、完整梯度读写/哈希/原值保存与退出；不是每训练步吞吐。

所属树RSS峰7,458,185,216字节（约6.95GiB），CUDA allocated峰2,771,697,664、reserved峰2,954,887,168字节；原始npz16,986,885字节，完整联合地图1,248,337,792字节。固定owner1200/worker1080/watchdog1105秒，已验证独立E2791200 schema只在新descriptor创建时使用，旧900组件保持。CPU核对原descriptor/deadline未更新。

最终Double参数/buffer完整hash前后相同，回原dtype保持源E9全encoder；全部模式/原开关、batch size、Python/NumPy/CPU/CUDA RNG恢复，参数.grad一直None。原Popen物理关闭、所属Job空且关闭、原PID/birth已不运行；原E282/E281/E277及预检拒绝源码/材料保持，正式论文草稿未改。

## 论文意义与下一项

本轮把连续性辅助目标的梯度一致性扩展到真实原训练与推理状态切换的完整实现：原CFM引发BN变动后正确释放/恢复，组合与重新构建的分项参考在self_history三个参数门一致。这补齐所选自身历史单位的高精度工程证据；不覆盖旧Float32失败或证明训练质量、默认Double训练可行。

下一仅原cold_start完整60帧两fresh路径，原CFM active0..3、无warm/独立history，9602模块调用/11VJP；第一cold窗known0，其余known20，反向known顺序600×20后200×0，不能照搬self全20。沿用两RAM地图/完整磁盘地图，预算/源码与物理预检另行冻结。本轮仅交付来源绑定下一设计，未cold额外GPU或开训。新Float64原完整两分支目前self通过/cold未执行，即所选两种单位1/2；同片同seed的开发诊断不能当独立质量样本。

证据：[冻结r2协议](../../logs/e283_original_two_fresh_branch_self_reference_20261014_r2/protocol_v1.json)、[真实终态/资源](../../logs/e283_original_two_fresh_branch_self_reference_20261014_r2/actual_outcome_v1.json)、[CPU作者复核](../../logs/e283_original_two_fresh_branch_self_reference_20261014_r2/author_review_v1.json)、[113原始数组](../../logs/e283_original_two_fresh_branch_self_reference_20261014_r2/raw_two_fresh_branch_self_reference_v1.npz)、[完整组合梯度](../../logs/e283_original_two_fresh_branch_self_reference_20261014_r2/weighted_combined_gradient_full.bin)、[原预检拒绝](../../logs/e283_two_fresh_storage_revision_preflight_20261014/preflight_rejection_v1.json)、[新存储计划](../../logs/e283_two_fresh_storage_revision_preflight_20261014/plan_r2.json)、[下一cold完整参考](../../logs/e283_original_two_fresh_branch_self_reference_20261014_r2/next_original_full_cold_two_fresh_reference_design_v1.json)。
