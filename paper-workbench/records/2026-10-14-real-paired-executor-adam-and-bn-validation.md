# 真实配对执行器、完整Adam与BN提交的零更新验收

R-2026-10-14-018 / E-286 / D-236，2026-10-14。**第三版完整真实GPU运行与CPU作者复核通过，参数更新0；两组各2步的局部试验执行协议已准备，尚未启动。** 两次旧失败、源码和资源回执保留，不拼接中间通过项。默认精度/旧Float32门0/2、质量NOT_EVALUATED与正式长训未放行均保持，非独立审查。

## 真实接通的执行链

新[受控执行器v3](../../assets/experimental_rollout_pair_executor_v3.py)用原生所属Job、原始QPC固定截止、父进程硬停止/STOP、RSS/CUDA/日志预算、原Popen物理关闭和Job空关闭。validation与trial分开命名空间和CLI，验证结束不会自动启动参数更新。真实UniDiffuser、原trainer.forward/backward_G、实际CFM9项/sem、原RK4/50/四窗及8实时目标均执行，未以模拟模型或回调替代模块。

两组串行从完全相同E9加载：原encoder完整hash47bc45d1…200be5，保存Adam完整hasha085aef7…b4231799；实际Double模型hash与既有派生值相同。全部552参数/156,042,224坐标覆盖，每组552个Adam step保持1510，两个Float32源动量全部312,084,448坐标无损提升并以回读原值逐值核对，实际Double动量2,496,675,584字节。原LR0.0002、betas0.9/0.999、eps1e-8、weight_decay0、amsgradfalse保持，foreach=false按提案；不重置动量。初始化在forked RNG内，不让第二组构造推进随机状态。

两组初始完整模型/Double Adam/模式及Python/NumPy/CPU/CUDA RNG哈希完全相同。初始ordinary冷60帧及self40+20、warm34帧字节复现E283/E284；source数据/条件/统计和旧证据持续保护。

## 梯度赋值、裁剪和B1的实际行为

真实库函数在每种单位分别执行原CFM VJP/消耗并释放图、保存原B1、恢复B0，再为候选构建完整eval滚动图及一次0.125联合VJP。基线original-only和候选original+rollout四份完整梯度内容digest逐一复现既有validated方向；每份全552张量/156M坐标流式哈希，原始固定样本共17,664值保存。此处是新执行API的集成复现，不是又增加独立数学参考或质量样本。

完整真实CPU总梯度按名字/shape/dtype赋给CUDA parameter.grad，在保存的真实Adam常驻条件下执行一次全局L2 clip0.5。四阶段前clip范数分别约3168.754、3189.259、1834134.213、1927659.300，后clip均约0.5；这些只核验实现，不能用来选择新系数或推断学习质量。每次在所有图消耗后提交完整原B1一次，BN计数确实只+1，然后validation恢复B0、清空.grad。没有调用optimizer.step。

最终两组完整Double参数/buffer、Double Adam及execution哈希分别回到初始同一值，原Adam counter1510保持，实际更新0。trial代码路径则在成功Adam step后提交原B1一次，并清空.grad；真实step本轮仍未执行，其峰值/行为不被零更新验收替代。

## 导出失败、变量生命周期修正与完整重验

v1已执行内核后在末端原始数据保存前触发24MiB未压缩估算上限。8份B0/B1重复记录两个[1,1200,512] Double PE及BN，未压缩总约78,676,096字节；整轮FAIL、没有完整worker result/raw，不能把stdout中间成功当准入。失败owner 644.657秒，原Popen/Job回收完成。

v2改为按实际dtype/shape/raw SHA无损池化，每个stage/tag/原buffer名字保留完整映射，值相同的PE不重复写入；CPU原数据验证64处buffer都能逐字节还原。未更改数学、24MiB未压缩reserve、32MiB实际输出或900/780/805秒固定预算。随后v2在清理临时数组时，重复删除已在池化循环删除的a而UnboundLocalError；owner 193.687秒，FAIL和资源回执保留、更新0。

v3仅移除该重复删除、保护两轮失败原件及新namespace，完成独立完整运行；**验收只使用这一轮完整结果**。实际64处buffer映射到15份原值，全部原B0/B1各名字/shape/dtype/字节由CPU与既有完整原数组核验，原数值和观察覆盖没有省略。

此外，trial失败若没有完整worker结果，实际更新次数记录为UNKNOWN/null；不把可能已发生的部分参数更新默认写成0。该报告修正不构成执行optimizer.step的证据。

## 实际成本与CPU复核边界

实际joint/audio/expression/gesture调用各5204：初始cold800+self1000，基线两CFM各1，候选cold1601+self1801；总6参数VJP。owner 650.594秒（10.84分钟），树RSS峰7.338GiB，CUDA allocated峰4.908GiB（5,270,060,544字节），reserved峰5,465,178,112字节；在原8GiB RSS/6GiB CUDA内。包含两次加载/原值转换/完整哈希、初始生成、梯度收集/裁剪、归档及退出，不是训练步吞吐。

原始npz 2,937,957字节、23数组，CPU重核64个buffer映射、17,664实际样本、全部初始真实轨迹/目标支持/16目标标量、两组Adam元数据/状态起点及QPC未续期；模型/Adam/modes/RNG最终相同，原worker PID/birth已不运行、原句柄关闭、Job空且关闭。完整新梯度/动量地图未导出或在CPU重新执行；完整值恒等和转换属于真实GPU worker计算与作者审查，不声称独立全图证明或新动画质量。

## 已准备、尚未开始的具体局部试验

[试验协议](../../logs/e286_local_pair_trial_20261014_r3/protocol_v1.json)绑定同一已检source/material/输入与当前物理预检，原生owner1200/worker1080/watchdog1105秒、6GiB CUDA/8GiB RSS、日志32MiB/两份推理权重3GiB、场调用上限8804；串行两组相同E9/保存Adam、先cold再self各2次更新，总计4。没有自动衔接、重试、扩大、默认替换或sealed输出读取。

两组只差候选附加八项各0.125的完整rollout梯度。该系数仍是工程值、未从范数/余弦选权重。试验做共同初始parity及第2步后的真实纯输出，用姿态/区域连续性/动作幅度/左右手指/表情及范围逐案筛查；任一回归停止候选，没有连续性改善则不进入下一阶段，不选择中间best。更新失败则保留未知/部分状态，不扩大预算或把失败当0更新。

这是一条已见Scott、一个seed、两重叠单位的有限学习/执行检查，非独立样本、五轮pilot、泛化或最终论文质量证明。论文目标仍是完整自由生成监督能否改善连续性且守住联合质量；执行器现在已接通，**下一实际动作是这个明确4次更新的局部对照，而非继续添加梯度/异常检查**。按照此前会话边界，继续推进只授权有界零更新工作，真实参数更新需用户明确开始。本轮仅准备启动，不消费该协议。

证据：[r3冻结验证协议](../../logs/e286_pair_executor_validation_20261014_r3/protocol_v1.json)、[r3真实终态/关闭](../../logs/e286_pair_executor_validation_20261014_r3/actual_outcome_v1.json)、[作者CPU复核](../../logs/e286_pair_executor_validation_20261014_r3/author_review_v1.json)、[原始去重数组](../../logs/e286_pair_executor_validation_20261014_r3/raw_v1.npz)、[v1失败](../../logs/e286_pair_executor_validation_20261014/actual_outcome_v1.json)、[v2失败](../../logs/e286_pair_executor_validation_20261014_r2/actual_outcome_v1.json)、[去重来源绑定修订](../../logs/e286_buffer_export_revision_20261014/revision_CPU_review_v1.json)、[变量清理修订](../../logs/e286_buffer_export_revision_20261014/cleanup_lifetime_revision_r3.json)、[有限试验协议](../../logs/e286_local_pair_trial_20261014_r3/protocol_v1.json)、[E285配对设计](2026-10-14-precision-decision-and-local-paired-intervention.md)。正式论文草稿未改。
