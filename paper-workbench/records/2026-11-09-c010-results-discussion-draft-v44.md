# C-010结果与讨论v44：原九项缺失链诊断的完整有界合同

2026-11-09。接续[v43](2026-11-09-c010-results-discussion-draft-v43.md)的[唯一审查任务](../../logs/c010_detached_preclip_stationarity_JSON_20261109_v1/next_single_unit.json)。**判决：准入一个完整、零更新、同值前向的诊断设计；运行授权尚未激活。** 它检验原E9在一个固定训练窗、t=0.5及两种前缀模式中，原九项反传是否存在数值可分辨的E条件缺失链项。不是取消detach的训练方案，不生成动作，不开启质量批次，也不消费v41已关闭的预算或准备。

本轮完成排重、信息/梯度可识别性和实现路径审查，冻结样本、对照、计数、状态及退出合同：[完整协议](../../logs/c010_missing_chain_diagnostic_design_JSON_20261109_v1/protocol_proposal.json)、[准入与剩余门](../../logs/c010_missing_chain_diagnostic_design_JSON_20261109_v1/admission_verdict.json)。**没有运行Torch、数组、权重、VJP、远端命令或新质量测量；没有创建运行claim/owner/grant。** 后续只允许一次完整实现、受影响检查及全部门后的自主一次执行；不再拆分接口准备队列。

## 已有合法证据的排重

只读工作台文字、被引用的JSON标量/元数据和源码，没有跟随其NPZ、梯度向量、checkpoint或封存输出链接。

| 已完成工作 | 已有量 | 与本问题的区别 |
|---|---|---|
| [E265真实九项梯度与BN安全重算](2026-10-13-real-joint-cfm-gradients-and-bn-safe-replay.md)及原author_review_v1.json | 原图普通/重算梯度一致、状态控制；未导出原始梯度数组 | 不能由原图一致推出被detach路径的全链梯度；本轮不重做重算或BN修复实验。 |
| [E299停止梯度契约](2026-10-14-real-directional-derivative-and-stop-gradient-contract.md) | 真实参数微扰与物理VJP的有限方向失配 | 目标是生成后的物理监测量，不是固定训练桥上的完整九项。 |
| [E300完整条件与生成历史物理梯度](2026-10-14-full-forward-condition-and-generated-history-gradient.md)及原author_review_r2.json | 当前条件与生成历史两路径、物理导数6/6方向核对；零更新 | 明确未认证原CFM及辅助loss为重新运行loss的全导数。新训练GT前缀是外生给定量，不恢复生成历史的梯度。 |
| 当前I/AT原图接线与原参数layout | 原九项及原detach的伴随量/训练接线 | 没有由这些已审合法回执取得训练`J_cᵀλ`。不把原图G→E零梯度当作全链项为零。 |

结论限于**本轮审查的合法证据中未发现该训练量**，不声称扫描了所有历史或封存内容。E300的物理正结果和所有旧失败保持，不能用本设计抹去或重跑它们。新测量的变量及目标均不同。

## 可识别的最小对照

沿v43冻结源码，E输出为e，G入口音频张量H由256维原共享音频及最后51维的detached表情条件c拼接。`MotionTransformer.forward`在原518行恰按这两个块拆开。注册**仅观察、返回None**的E输出hook与G入口hook，便可在原图取得

`d = grad_params L_nine`，

`λ = grad_H L_nine[..., last51]`，

`Δ = VJP_params(e, −t_condition · P · stop_gradient(λ))`。

L_nine直接来自原`backward_G`构造的全部九项，不另选G损失。E自身loss不在G入口H的下游，因此该切片正是G损失对c的偏导。λ必须作为固定cotangent，不能反传它自身再引入Hessian。P必须采用**实际给定前缀的自由表情mask**；已知区的λ可以非零，但不得把它乘进E生产者的缺失项。G私有参数对e不连通，Δ的该块应为零/None；不要求每个原图梯度非零。

仅将d＋Δ称为“全梯度”还缺独立接线核对，所以第二次前向采用同值诊断参考：原源码仍实际执行，包括原detach；仅在这个私有参考pass的G入口hook中，以原E输入、E输出、实际时间及给定前缀按原公式重建**保留生产者链的c_live**，替换最后51维。替换前必须逐值确认`c_live.detach()==原c`，其余256维保持原张量路径；原已知GT前缀仍是外生常量。这个参考只改变本次诊断的反向路径，不写回生产源码、默认推理或原训练策略。取得独立`g_F=grad_params L_reference`，逐参数核对`g_F=d+Δ`。

时间选0.5，使训练桥t、网络500时间嵌入及原条件重建`timesteps/1000`在FP32中一致；实现仍须从实际E调用捕获后者，不以未来任意时间的实数恒等式代替浮点源码。原固定桥注入器只替换原flow中两处噪声/时间抽样，沿用已验证的`FixedBridgeInputs/installed_fixed_training_loss`源码闭包；不改原桥、标签、损失或状态变量。

每case先原图A、后参考B；B从相同参数、buffer和RNG重新开始。全部模型输出、端点代理、桥目标/时间/上下文/mask、九项和总loss须逐值一致；全部post-forward buffer及RNG须相同。只用eager原模型，不用checkpoint重算、编译或生成器。原图3次AD调用，参考1次：每case为3次参数VJP加1次输入VJP。

## 样本、问题与判决边界

冻结原训练缓存索引**0**的一个34帧窗口，B=1、G141/E51、实际音频/身份/Hubert/sem及原训练归一化；不读val/test，不搜索片段或挑结果。用原前缀maker分别强制no_prefix与known20两分层，known20保留原0.02增强；它是GT前缀诊断，不是生成自历史。t只有0.5，共用预冻结标准Gaussian Z；噪声、前缀增强、模型随机性种子见协议。两模式共享同一GT，不作为两个独立数据样本。

H_local_null是这两例在预定FP32误差尺度下均没有可分辨Δ。任一完整受控case分辨出Δ，即反驳此**有限支撑的全零解释**；不能外推总体期望非零、实际抖动主要起因或新动作收益。两例均未分辨只能写“这两例未解析”，不写总体不存在，也不追加seed/时间/窗口。

原九项/权重及源绑定完全保持：1000主FM、1000角vel、250tail、500角acc、100角jerk、1000/500/100表情三差分、100 x0 smoothL1；保留实际sem与原192分母。报告θ、β、共享ϕ及全部参数的norm、inner product、Δ/d比、`g_F−d−Δ`残差和None/零支撑；绝不从单一grad范数选择loss、方向、步长或训练。

独立加和控制固定为每坐标误差不超过`1e−6 + 1e−4·max(|g_F|,|d|,|Δ|)`。满足全部控制后，仅在`||Δ||₂ > 10[||g_F−d−Δ||₂ + eps32(||d||₂+||g_F||₂)]`时标记“有限case已解析非零”，否则UNKNOWN_RESOLUTION，不调阈值。点积`g_F·d`只报告同一固定图/同一case的AD配对；未做有限差分或不可微点认证，不能据其符号宣布实际有限Adam更新或普通前向risk上升/下降。

## 冻结成本和状态合同

| 类别 | 一次完整合同上限 |
|---|---|
| 训练窗/条件 | 1个train窗口、2模式、1个时间、1个Gaussian噪声；不重采样 |
| 神经前向 | 4次joint root；audio/E/G各4次，不把子模块数误写成额外root |
| AD调用 | 8次：6次参数VJP＋2次G入口输入VJP；create_graph=false |
| 更新/优化器 | 0次；不构造Adam、不调用trainer.update、Tensor.backward或optimizer.step，不赋值parameter.grad；backward_G仅构造原loss |
| 动作生成/完整质量 | 0个full60动作、0指标producer、0质量consumer/Q；姿态/幅度/表情/协调/全部质量成本均未新测 |
| 权重/梯度输出 | 0个checkpoint、0个向量文件；原始梯度仅在LAN RAM临时存在并逐参数归约 |
| 新研究墙钟提案 | 600秒：setup180、测量240、状态/哈希收束120、退出60；首次研究worker前就冻结 |
| 新准备/传输提案 | 独立600秒，一次闭包；尚未开始，不从旧7200或其它余额划拨 |
| 资源 | 1个CUDA:0 worker，RSS≤6GiB，allocated≤6GiB，reserved≤7GiB；CPU线程1，数据loader worker0 |
| 存储 | 诊断JSON/审计总≤32MiB、单JSON≤1MiB、原始梯度RAM≤2GiB；原32GiB共享family总账/全部旧根继续计入 |

现有E9完整文件SHA `7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9`，模型内容SHA `47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`。原156042224坐标/FP32参数layout按已有合法metadata SHA冻结，实际模型必须逐名字/形状/顺序匹配。只读E9及训练缓存，不读旧梯度向量/封存输出，不复制checkpoint或处理Adam moments。用原类`__new__`与原loss方法构造无优化器诊断trainer，避免误用会加载Adam的训练backend构造器。

所有数值工作只在固定192.168.50.158、WIN-V3J7UIJ7742、Administrator、原ED25519 pin下执行；复用原固定connector。运行前重新验证身份、源/parent/缓存manifest/stat SHA、实际索引0来源、完整IO根与共享family总账、当前运行态及原启动资源门。旧可用空间观察不能充当这次门；任何未知/缺失不扩大资源或改样本。原启动free GPU10GiB/RAM16GiB/disk48GiB、运行free disk16GiB保持，实际角色上限更低。

同一新worker内记录入口Python/NumPy/Torch CPU/CUDA RNG、后端flags、全部module modes/共享opt别名、parameters及全部buffers。A/B之间恢复初始buffer/RNG；每case后恢复同一E9状态。全程参数version/字节不变、grad为None。最终逐字节恢复本次入口RNG/flags/modes/opt与模型状态，移除所有hooks/私有method binding、释放图和临时向量，核验实际allocated/reserved及源SHA。所有本次创建的controller/owner/worker/watchdog/准备helper均保存PID＋创建身份并确认退出；缺原生码、身份或恢复证据就记UNKNOWN/STOP，不以日志空或进程名称代替。

新root/work/claim须不存在，禁止覆盖旧状态；一次claim、一次fresh grant、一个worker，失败不重启同一身份或自动发v2/扩预算。若已有本任务活动owner，只续接同一PID/创建身份。预检失败不进入Torch研究；中途失败保留实际已完成计数及raw null，未完成case不填零。仅已SHA封闭的JSON可在剩余同一研究截止内收束；STOP后不重新模型运行。新准备从下一完整实现的保守起点独立计时，540秒仍未齐门则停止启动并在600秒内保存STOP/清理；不再次超时后以研究预算覆盖。三次相同真实阻塞无新信息时关闭重复动作并记录解除条件。

## 本轮降低的不确定性与保留项

本轮确认当前训练缺失链项不同于已完成物理/重算证据，并给出无需生产源码改动的可测切点；补齐独立全链参考，避免用自加和假认证。完整运行尚未实现、硬件/SHA/状态门尚未实际重验，所有梯度科学结果保持UNMEASURED。CPU/源码通路及合同成功不是动作质量证据。

I/AT各755、v5原完整九项负结果、六比较REGRESSION_STOP/17340成本/30核心、H_P_DEFICIT_ONLY=false及全部收益退化不变。自然度NOT_MEASURED、协调NOT_ESTABLISHED、原neural最终RNG/flags UNKNOWN、旧IO11/observer UNKNOWN、32MiB、旧连续180秒NOT_CERTIFIED保持。v41准备671.384854/600秒、超71.384854秒STOP和helper创建身份NOT_RECORDED保持；不恢复2×2准备或借其未启用额度。用户代码、默认推理不改，无Git提交推送或其它服务器操作。

## 唯一下一步

按本完整合同一次实现无优化器诊断、只验证受影响的hook/固定桥/九项/状态与预算连接，并在全部静态和固定主机实际门通过后自主激活**新的一次600秒零更新诊断**，完成两case、全成本、恢复/退出及SHA收束；不要求开始口令。准备/传输另限600秒，未满足则原样STOP并转独立分析，不拆准备版本或神经探针队列。本轮仅设计准入，实际grant/claim仍未创建。无论Δ是否检出，都不自动开训练、取消detach或新增质量批次。
