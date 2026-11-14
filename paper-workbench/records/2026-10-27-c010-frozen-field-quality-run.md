# C-010：独立真实三轨固定16例质量运行

**已完成：[完整结果与原联合STOP](2026-10-27-c010-frozen-field-quality-result.md)。** 全16例38400场、16次合法标签解析、0训练，17698项独立读回通过，资源关闭。以下保留启动时的范围和技术重启记录，不再是活跃运行或待重跑任务。

## 固定工作与边界

原8个已开放开发片段×原两种子1234/4321，全16例、三条轨迹：E9完整参考、E140原生对照、E140手臂＋独立E9保护组合。每例3×800、全批38400逻辑场，0AD、0参数更新、0优化器。模型、原CFG关闭、FP32、RK4/50、条件、四窗及自身历史规则固定；不扫增益、不挑片、不选best、不读sealed。

所有生成完成且worker/Job退出后，独立CPU scorer才可读取原16份合法评分标签，各读一次并用于三轨共同评价。先核对全部47数组/例的形状、噪声内容、各自10:30历史、提交所有权及R/A保护，再打开第一份标签。原E9完整评分必须精确复现。三组比较分别保存全部核心、原289局部代价及例外，不用新总分，详细成本分文件发布以避免旧8MiB汇总故障。

仅A对独立R有168维逐值结构保护门；N对R和A对N是物理代价比较，不假称它们的保护区彼此相同。保留世界空间手部代价；局部指旋转相同不保证世界协调或自然度。

## 独立运行器

- [核心数据/生成/评分](../../utils/c010_frozen_field_quality_v1.py)：绑定真实E9/E140内容与原推理配置；不调用旧训练入口，不实例化Adam或小头。
- [首版owner](../../assets/run_c010_frozen_field_quality_v1.py)与[修复版owner](../../assets/run_c010_frozen_field_quality_v2.py)：复用已验收的Windows Job、release握手、独立watchdog与收尾函数体，在新命名空间工作，不修改旧runtime全局。
- [修复契约](../../utils/c010_frozen_field_quality_v2.py)：仅允许下述零模型元数据故障的一次技术重启；独立owner还检查每例360秒截止。字段/工作范围、规则和原绝对时钟不扩展。
- [最终独立JSON读回器](../../assets/readback_c010_frozen_field_quality_v1.py)：只在owner结束后读保存评分，重新核对按源片/种子池化、全部代价、原门和精确进程身份；不重算动作或读取标签。

总worker绝对4800秒、watchdog4920秒、owner4980秒，CPU评分240秒；逐例360秒，Job RSS8GiB、GPU allocated6GiB/reserved8GiB。启动要求主机可用12GiB、GPU空闲9GiB、输出盘1GiB，输出128MiB/日志8MiB；有限上限不是耗时保证。worker与owner独立执行截止，非仅协作取消。每次输出及消耗收据独立保留，无追加训练或默认晋级。

## 模型构建前的元数据失败及技术重启

[首次尝试](../../logs/c010_frozen_field_quality_single_20261026T221645Z/actual_run/lifecycle_v1.json)在第一个权重文件stream验证处停止：首版错误将E9大小填成E140的1,878,148,842字节，实际E9为1,878,148,394字节。两文件的实际SHA分别仍为原E9 `7c612e00…cd9f9` 和原E140 `e6fee009…a7a8b`，未更换或修改权重。0模型实例/场/标签，GPU allocated峰0；读过权重文件进行哈希，但没有模型构建或参数更新。全部进程与Job已关闭。

保留初版源码、协议、失败和输出；首版及启动前草案不改标成功。修复版只纠正E9字节元数据，在新命名空间复用相同生成、评分和生命周期函数。它是**一次实际技术重启**，不是原owner继续存活；新token的worker/watchdog/owner截止均夹在原token绝对时钟内，不重置预算。旧尝试场数0，计划的实际生成仍只有固定38400场/16标签，不自动再修复或重试。

[首次结果](../../logs/c010_frozen_field_quality_single_20261026T221645Z/actual_run/generation_result_v1.json)、[修复禁用协议](../../logs/c010_frozen_field_quality_runtime_20261027/disabled_protocol_v3.json)、[修复尝试绑定](../../logs/c010_frozen_field_quality_repair_single_20261026T222047Z/enabled_protocol_v1.json)、[当前模型认证](../../logs/c010_frozen_field_quality_repair_single_20261026T222047Z/actual_run/loaded_states_v1.json)。两个默认执行标志与训练标志仍为false；只有这一绑定单次尝试启用。

本次不区分充分训练与目标失配的唯一根因，也不能把旧E140的11.66%收益移到当前16例；回答的是已有已学手臂作用能否在新独立保护结构下得到完整联合收益。旧STOP保持，等待全批和CPU质量结果。
