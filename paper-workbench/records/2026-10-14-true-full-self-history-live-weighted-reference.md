# 原完整自身历史实时损失的全参数加权参考

R-2026-10-14-013 / E-281 / D-231，2026-10-14。**真实完整40新提交+独立20历史的联合与8分项参数参考通过，552参数/156,042,224坐标原数值容差超差0。** GPU执行和CPU作者复核完成，非独立审查。结合E279，新Float64完整滚动参考所选cold/self_history两种单位为2/2；它们来自同一Scott片和seed，不能当两份独立质量样本。旧Float32原完整两分支门0/2保持、训练NO_GO、质量NOT_EVALUATED；无优化器更新/正式训练/sealed输出读取或默认精度改变。

## 原始单位与完整实时目标

实际E9/source0/Scott26/seed144123，原mel/HuBERT和speaker零基1，warm物理窗0生成34帧在图外且detach，入口预测历史取warm10:30；真历史GT10:30。active物理窗1..4各提交20:30共40新帧，GT30:70，20历史/10提交/4lookahead与RK4/50保持。全部8目标在本轮新轨迹上经原compute_rollout_objectives实时计算，dt1/15/amplitude block10，未用旧cotangent或填充/重复/短目标。

普通/checkpoint完整40提交、34warm、20入口历史和8标量逐位相同；全部前向/历史/真目标字节及完整156M联合梯度digest精确复现E280。原Float32实际noise/time工厂和Float32时间特征公式/值仍保留，诊断Double网络及轨迹/目标算术沿用E277–280原适配边界，生产代码/默认训练精度未改。

## 同图联合与8分项真实参数参考

同一完整checkpoint图上执行联合1+8个原未加权标量VJP；按原目标顺序以0.125工程系数在CPU Double逐参数alpha-add。原始样本和digest先于任何加权取得。保留两份完整CPU联合/参考地图，分项逐参数收集后释放；完整156M容差判定在真实worker执行。

| 全参数指标 | 实测 |
|---|---:|
| 参数张量 / 坐标 | 552 / 156,042,224 |
| 冻结容差 | atol1e-6、rtol1e-4，以参考绝对值为参照 |
| 超差坐标 / 张量 | 0 / 0 |
| 数值不同坐标 | 149,927,277 |
| 最大绝对差 | 7.639755494892597e-11 |
| 联合L2 / 参考L2 | 1927587.342406606 / 1927587.342406606 |
| 差量L2 / 相对差量L2 | 2.590196852047493e-09 / 1.343750705902444e-15 |
| 余弦 | 0.9999999999999998（浮点汇总值） |
| None拓扑不一致 | 0 |

联合与参考不是逐位一致；通过的是冻结数值容差。8分项均连接552张量、各自非零290张量；两完整联合/参考覆盖全部原参数。0.125仅为原工程值，不据范数/余弦选择lambda、频率、步数或质量阈值。

## 九次反向的历史与原始值复核

两初始路径各200warm无梯度、800active；普通全1000无梯度，checkpoint仅warm无梯度。首active入口历史为图外warm常量，后3窗生成历史全部Double/fullgrad。全部9次反向均800active、warm重放0，前缀grad记录按600True/200False逆序保持；所有反向known mask20。实际时间点及3个真实时间特征全部与active前向逆序一致，没有短路重放。

62个原始数组包括完整两前向、两warm、两20预测历史、真40GT/20真历史、11条time和33条grad/prefix-grad/known时序，以及联合/8原未加权分项/参考共10份梯度样本。每个552参数按预冻结均匀8坐标取4416点，共44,160个实际Double梯度值。CPU由8份未加权样本按同序0.125重新累加，全部参考样本精确重现、样本超差0；逐值差量/容差与全部552指标及156M坐标汇总一致。

CPU从本轮40新提交和独立20预测/真历史重算原8标量，最大GPU/CPU差5.820766091e-11，完整/缝/内部支持端点计数相同。作者review不是独立审查；**完整156M原始参数地图未导出或在CPU独立重算**，固定样本不替代独立全图证明。

## 实际成本和资源退出

1000普通+1000checkpoint初始+9×800active反向，共9200实际联合/音频/表情/手势调用各；实际完整11阶段日志保存。普通45.755682秒、checkpoint初始58.925420秒，9VJP合计770.205654秒，owner 922.454000秒（约15分22秒），不能作为实际每训练步成本。

所属树RSS峰7,749,279,744字节（约7.22GiB），CUDA allocated峰2,759,765,504、reserved峰2,875,195,392字节。两CPU完整Double地图共2,496,675,584字节。启动前实际GPU至少8GiB/free host至少16GiB预检，固定8GiB RSS/6GiB CUDA/32MiB输出；沿用已原生验证且字节绑定的独立E2791200 schema，owner1200/worker1080/watchdog1105秒。CPU核对原descriptor与case deadline未变；没有续期或重试，旧900组件保持。

实际Double参数/buffer完整hash前后相同，回原dtype保持源E9全encoder内容；所有模块模式/开关与进入CPU/CUDA RNG恢复、参数.grad全部None。原Popen句柄物理关闭、所属Job空且关闭，原PID/birth CPU观测已不运行。原E280与E279结果/源码/材料保护保持。

## 论文意义与下一缺口

所选两种完整滚动单位的高精度联合/分项一致性成立，进一步支持前期梯度差异的精度敏感性解释。它验证跨窗口连续性目标和自身历史回传的执行基础，尚未证明全部旧Float32失败已修复、Double适合正式训练或动画质量改善。

剩余训练入口缺口已具体到**原完整两分支生命周期**：实际train-mode原CFM final_loss反向、记录B1、释放原图、恢复B0，再在eval-mode原完整轨迹上反向；combined与reference需各自从头建立原CFM和rollout图，比较original_total/rollout_weighted/total三个全参数门、B1和输出/历史。当前E277的CFM单独检查与E279/E281的同图9VJP不能替代该集成门。

下一有界工作先实现并测一个fresh self-history combined-only完整两分支成本，再签发fresh参考预算。按现有真实源码AST，原RK4计数cold9600/self10200，另各2个实际CFM字段调用，总模块计数须区分9602/10202；不照搬本轮9200或保留六份完整Double地图。三保留CPU地图至少3,745,013,376字节，整树预算须实测后固定。本轮仅交付该来源绑定设计，执行器/预算未签发，未启动额外GPU或训练。

证据：[冻结协议](../../logs/e281_live_self_history_full_weighted_reference_20261014/protocol_v1.json)、[真实终态及资源](../../logs/e281_live_self_history_full_weighted_reference_20261014/actual_outcome_v1.json)、[CPU作者复核](../../logs/e281_live_self_history_full_weighted_reference_20261014/author_review_v1.json)、[62原始数组](../../logs/e281_live_self_history_full_weighted_reference_20261014/raw_self_history_live_weighted_v1.npz)、[下一原两分支设计](../../logs/e281_live_self_history_full_weighted_reference_20261014/next_original_two_branch_admission_design_v1.json)、[冷启动对应记录](2026-10-14-true-full-cold-live-weighted-reference.md)。
