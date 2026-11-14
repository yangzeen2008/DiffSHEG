# C-010 独立零更新评价已实现，首次启动在显存准入STOP

2026-11-06。承接[保存终点及发布修复](2026-11-06-c010-saved-endpoint-publication-and-evaluation-handoff.md)，用户继续推进本次独立评价；没有执行新的训练。

## 新入口

新增[评价后端](../../assets/c010_saved_endpoint_evaluation_backend_v1.py)及[默认关闭评价控制层](../../assets/c010_saved_endpoint_evaluation_runtime_v1.py)。[准备器](../../assets/prepare_c010_saved_endpoint_evaluation_v1.py)为20261106_eval_v1生成独立命名控制副本、单次许可、外层supervisor和新输出路径；不复用原训练许可或输出。

计划与backend的training_authorized均false，evaluation_authorized为true。阶段仅SETUP→30条生成→固定风险→评分装配→CPU评分→终审，没有训练段。新进程预算为生成24000＋风险768＝24768调用，训练调用／更新均0；历史3010训练调用／1510更新只作为来源记录。

原生成方法继承不改，推理Trainer保持test模式且无optimizer，参数冻结；释放前新增完整状态摘要与无梯度核对。原固定风险数值主体保持，只有第一准入、三处实际计数断言及保存终点路径身份适配；原评分方法只适配两处子角色transport与一处最终计数，公式、网格、标签屏障、全部收益／退化及联合门保持。未调用独立历史worker或增加新样本。

训练入口run_owned／run／父点恢复／训练arm／检查点写入共五处封闭，CPU直接调用均拒绝；评价IO额外拒绝训练checkpoint／RNG／恢复收据。实际评价计算作用域还设置Optimizer构造和backward／autograd.grad禁止钩子；这些模型路径尚未运行，不能以静态接线冒充动态验收。没有构造Dataset，原read-only缓存目录树授权移除，只保留预定输入包与精确归一化文件。

新源码编译、风险计数变换后逆变换的全方法AST一致性、评分变换数量、默认关闭／命名激活差异及全部source绑定核对通过；没有重跑旧恢复、Dataset边界或评分语义研究。CPU检查未导入Torch／NumPy。

## 实际启动结果

[本次消费与停止回执](../../logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v1/activation_consumption_v1.json)：外层实际创建1次owner，约0.453秒技术STOP；控制台精确原因Admission single GPU reserve。原准入要求单卡空闲≥10240 MiB，未满足时停止，没有创建研究输出根、安装研究IO或启动评价worker。模型加载、生成、固定风险、新评分、反向及更新均0。3个所属PID/create-time身份全部退出，清理错误为空。

启动瞬时nvidia-smi原始数值未持久化，不能补造。随后单独查询返回总12282／已用2015／空闲9983 MiB，比10240 MiB门槛少257 MiB；该值是停止后观察，不能冒充启动瞬时值。RAM约19.45 GiB、磁盘约118.52 GiB为同轮后置观察。WDDM列出的各程序显存均N/A，没有证据把缺口归因某一程序；没有关闭DJI Studio、浏览器、飞书或其他用户程序，也没有调整原资源门槛。

owner在创建输出根及其finally回执范围之前的准入步骤停止，因此研究根与inner owner_result均不存在；外层supervisor、控制台和单次消费记录构成证据，不虚构内部收据。本次claim已消费，入口不能重跑；没有自动重试、自动恢复或新队列。原训练10份干净checkpoint及两份e014保持。

## 下一步

当前执行阻碍是显存准入余量。资源满足原≥10240 MiB要求后，另建单独命名的一次零更新评价尝试，沿用本次已实现源码及固定支持，不重新训练，不复用消费claim，不重复旧研究。新入口尚未运行模型，后续生成／风险／完整质量和资源表现仍未知；目前不能给A/B优劣或训练不足／目标失配的新科学结论。
