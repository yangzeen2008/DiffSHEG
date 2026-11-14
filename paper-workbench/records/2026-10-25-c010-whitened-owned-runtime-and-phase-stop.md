# C-010：独立零更新进程实现、真实首次停止与路由检查修复

本次实现独立受限运行和CPU读回，完成7项不运行模型的流程检查，并真实尝试一次8场/1VJP/0更新核验。**实际在第1场内部触发选项保护而停止，0完整损失图、0AD、0优化器、0更新；进程及GPU资源已回收。** 随后以新版本修复检查位置，通过6项定向CPU检查，没有自动重跑真实GPU，也没有质量PASS。

## 本次新增实现

[运行器v1](../../assets/run_c010_whitened_zero_update_v1.py)接入已绑定的E9父模型、C32冻结头、白化新支路及原九项连接器。固定四个已开放训练来源各取既有第0/1抽样、每源首窗口，共8次候选前向，完整8图平均只求1次新3096参数VJP；不运行参考前向、RK4生成、Adam或更新。默认入口在token、输出目录和模型加载之前拒绝真实执行。

运行采用独立Windows Job、精确PID/创建时间、父子释放握手、独立watchdog、STOP、绝对截止时间、主机/显存/磁盘/输出预算。上限600秒总计、540秒worker、60秒CPU读回，Job RSS8GiB、显存allocated6GiB/reserved8GiB；启动要求主机可用12GiB、显存空闲9GiB。仅这一次启用协议及单次范围文件，原默认协议保持关闭，无自动重试/扩批。

独立CPU scorer不导入Torch或模型：核对8例隐藏特征及原九项损失精确复现，再用既有hidden、输出梯度、原第一层及固定对称根，独立重建两块V梯度与联合0.5裁剪。每块相对L2数值预算为`sqrt(eps32)`，另检查实际裁后联合范数；这些是执行一致性门，不是质量收益门。

已有训练join仍只物化16个已选窗口，并读取4份已开放训练端点标签作等价核对；不读取开发或封存标签。不能把这种历史标签读取记成0，也不能称为新独立质量评价。

## 不运行模型的7项流程检查

[新增验证](../../assets/verify_c010_whitened_owned_runtime_v1.py)覆盖真实CLI禁用、8场/1VJP账本、缓存读回运输夹具及损坏拒绝，并以无模型子进程实际走通正常、评分失败、STOP三条Job路径。三种场景均资源关闭，没有科学completion文件。结果为 `NEW_OWNED_RUNTIME_MODEL_FREE_CHECKS_PASS`，约2.391秒；没有Torch导入、模型前向、AD或标签读取。旧连接器/执行器套件未重跑。

## 真实一次尝试：入口正确，首次场内保护误拦

[本次目录](../../logs/c010_whitened_zero_real_20261025T064023Z/enabled_protocol_v1.json)基于用户继续推进真实GPU零更新验证的请求，固定8场/1VJP/0更新。启动前主机可用约20.07GB、显存空闲10532MiB，通过原资源门。已完成原训练join、加载并验证实际E9父状态及C32/几何组件。

实际第1场在手势输出的小头hook内调用新组件的全局父选项检查，报 `Parent inference options changed`。完成场数0、损失图0、VJP尝试0、更新0，CPU scorer未启动，无真实completion。worker在首次失败后退出，owner约9.125秒收尾，Job RSS峰值约1.884GB，GPU allocated/reserved峰值约1.313/1.334GB。Job无剩余成员，精确worker身份已退出；收尾后显存空闲回到10531MiB。

这次只计**1次真实场尝试**，不计完整场或8例核验成功。原训练join实际读取了16个选中窗口、4个训练标签等价文件；没有开发/封存输出访问。

## 为什么误拦，修复的边界是什么

已绑定的 `UniDiffuser._forward_impl` 正常临时切换 `expression_only`，并在调用手势分支时令 `expCondition_gesture_only='pred'`；外层 `forward` 在finally恢复入口三项模式。新组件v2在小头hook中途调用原本用于场边界的 `_unchanged_parents()`，因而把合法的手势阶段状态与入口快照比较。此前合成父模型没有模拟这段选项切换，因此旧CPU PASS不足以覆盖实际父模型执行阶段。

这解释的是**新增组件的执行保护错误**，不是FM动作抖动的底层原因或训练目标结论。

保留原v2和真实失败，新增[组件v3](../../utils/c010_whitened_arm_executor_v3.py)、[原损失连接v2](../../utils/c010_whitened_original_objective_v2.py)、[运行器v2](../../assets/run_c010_whitened_zero_update_v2.py)。未修改旧34392参数执行器或真实模型。

v3在父模型入口/正常出口及会话边界继续调用完整原检查；仅在已进入候选、实际手势输出hook内，比较明确的三项预期临时模式，其余选项、对象身份、参数/buffer版本、冻结状态和eval模式仍严格核对。它不改写现场选项来绕过检查。父退出hook清空阶段标记和mask；正常输出还立即检查恢复后的完整入口状态，checkpoint提前停止/异常也清理标记。

## 修复版定向CPU结果，原失败报告保留

首版定向验证有两处夹具错误：旧执行器复现时误传了新版适配器类，以及错误预期外层EvaluationGuard不会恢复泄漏的选项。该[CPU失败报告](../../logs/c010_whitened_zero_runtime_v2_20261025/route_phase_CPU_v1/phase_result_v1.json)保留。只修正独立[验证脚本v2](../../assets/verify_c010_whitened_route_phase_v2.py)及新禁用协议，产品修复源码未再改动；纠正后6项均通过：

- 忠实模拟临时路由，复现旧v2与真实失败相同的保护错误。
- 新v3在该路由内构建完整原九项图，并完成新参数VJP。
- 未知路由值、其他选项改写及冻结几何改写仍被拒绝。
- 选项泄漏到父输出仍被拒绝，外层保护随后恢复。
- 路由中异常退出清空hook、mask、阶段标记与锁。
- 带路由切换的4窗口checkpoint反向重计算完成，三项模式恢复。

纠正版共2407次合成场、2次合成AD，约6.360秒，采样RSS峰值573,804,544字节；包含参考800/候选1600次的重计算覆盖。首版失败验证另有2406合成场/2合成AD，不能抹去或计为通过。这些均非新增真实E9尝试。

owner、账本、NumPy读回等8个实现单元在运行器v1/v2间AST相同，因此保留前面的7项流程结果，没有重跑原子进程/旧连接器套件。新定向检查针对本次实际失败引入的阶段契约，不重复已有减抖研究。

## 当前交接

修复版[CPU协议](../../logs/c010_whitened_zero_runtime_v2_20261025/CPU_repair_protocol_v2.json)仍 `execution_enabled=false`、`execution_ready=false`、`training_authorized=false`，无队列或新启用文件。真实首次失败和原质量STOP保持。下一步是**修复版同范围一次8场/1VJP零更新GPU核验**，核对隐藏特征、九项损失和新梯度，不追加训练；本轮未执行第二次真实尝试。

证据：[7项流程结果](../../logs/c010_whitened_zero_runtime_20261025/model_free_checks_v1/model_free_result_v1.json)、[真实worker停止](../../logs/c010_whitened_zero_real_20261025T064023Z/actual_run/worker_result_v1.json)、[真实生命周期](../../logs/c010_whitened_zero_real_20261025T064023Z/actual_run/lifecycle_v1.json)、[6项修复检查](../../logs/c010_whitened_zero_runtime_v2_20261025/route_phase_CPU_v2/phase_result_v1.json)、[最新交接](../../logs/c010_whitened_zero_runtime_v2_20261025/runtime_handoff_v1.json)。
