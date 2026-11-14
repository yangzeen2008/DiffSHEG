# C-010：C64完成、E加载交接失败；C产物审计通过，未重试

**这一次单次运行已结束，未完成配对实验。** owner耗时2135.281秒（约35.6分钟），确认51488场、32次新增AD/更新，全部属于C组；C到64步，E保持32步。worker、owner和Job资源已关闭，没有重试、扩步或后续训练队列。最终开发标签没有解析，配对质量为`NOT_EVALUATED`，不能将本次错误解释为模型或损失方案的质量失败。

## 底层原因：执行器未满足加载器的进程契约

真实worker在[分支交接](../../utils/c010_ce64_ports_v1.py)中，先完成并关闭C组，再在**同一Python进程**为E组第二次调用`load_original_parents`。该[加载器](../../utils/c010_es_bound_inputs.py)每次都会调用[route_dataset_leaves](../../assets/e580_paired_recipe_methods_v1.py)，后者要求`datasets`尚不在`sys.modules`；首次调用建立包，关闭C的模型/优化器并不会卸载这个包。E组第二次调用因此在模型创建之前抛出`RuntimeError: Dataset package must be fresh`。

这不是显存耗尽、目标不收敛或FM抖动证据。前面的CPU参数恢复、账目、评分与Adam读回验证没有执行同进程的两次父加载，遗漏了这个运行交接契约。原始保护条件没有被修改或跳过，冻结生产者保持。

依据：[真实worker错误栈](../../logs/c010_CE64_authorized_single_20261026T113809Z/actual_run/worker_stderr.txt)、[E分支失败记录](../../logs/c010_CE64_authorized_single_20261026T113809Z/actual_run/E/branch_result_v1.json)。E记录的restoration为null，快照、梯度、更新读数及质量捕获均为空，训练ES标签读取0；错误位于父模型构造、Adam恢复及field hook安装之前。

## C64不是丢失的计算

在整个原worker和owner退出后，[只读审计](../../assets/audit_c010_CE64_stopped_C_v1.py)直接使用生产v2的原函数，不修改调度表达式、不使用替代Adam审计：

- 自身32步参数/完整Adam起点一致；33–64步33份快照和32份原始梯度，128个参数块更新满足原数值门。最大原门相对误差`4.079532712953317e-6`，没有放宽容差。
- C64的16例固定捕获顺序、head摘要、原非手臂/自身历史/提交保护、噪声及条件来源均通过；各例E9参考与原C32捕获逐字节一致。
- 用一个全新CPU子进程调用原routing两次，第一次成功、第二次复现同一异常；未加载模型、checkpoint或张量数据来复现该模块契约。
- 此次审计约3.828秒，峰值RSS404357120字节；新增AD/优化器更新/采样/开发标签解析均0，CUDA未初始化，旧生产者和本次保存文件绑定保持。

证据：[C64数值及16例原始保护审计](../../logs/c010_CE64_authorized_single_20261026T113809Z/stopped_C_CPU_audit_v1/result_v1.json)、[所选文件冻结清单](../../logs/c010_CE64_authorized_single_20261026T113809Z/stopped_C_CPU_audit_v1/plan_v1.json)。这证明C64更新和原始捕获有效，不等于C64动作质量改善。未绕过不完整配对的评分屏障，也未读取最终开发标签。

## 停止和资源回读

[原lifecycle](../../logs/c010_CE64_authorized_single_20261026T113809Z/actual_run/lifecycle_v1.json)及[worker回执](../../logs/c010_CE64_authorized_single_20261026T113809Z/actual_run/worker_owner_receipt_v1.json)均显示Job PID为空，资源关闭；原owner/worker精确身份均已消失。峰值Job RSS4775346176字节。停止后GPU查询空闲10336MiB，接近启动前10334MiB；这个外部读数只作释放旁证，不替代进程回执。

自动结果归档已经完成，[自动归档回执](../../logs/c010_CE64_authorized_single_20261026T113809Z/automatic_finalization_result_v1.json)没有触发任何新训练。原[机读停止摘要](../../logs/c010_CE64_authorized_single_20261026T113809Z/postrun_summary_v1.json)保留owner层通用退出码，本记录补充worker层真正根因，不覆盖原始失败证据。

## 推荐的下一项有界修复

改为每个配方拥有独立的全新worker进程，保留共同的预算、隔离和退出后评分屏障，让原fresh-only加载契约自然成立。下一次实现应检查真实父加载的生命周期位置，而不是重复已有评分或恢复套件。

为避免重做，保留已审计的C64及其16例捕获。若将来另行确认恢复学习，优先设计仅补E32→64、再合并两组原固定评价的方案：尚未执行部分为192032场、32次新增AD/更新；需要显式记录“旧C已完成工作”和“新E工作”的不同进程/尝试来源，不能把两次尝试伪装成一个完整新worker。这个数只是原预定账目余量，不是本轮启动许可或已验收执行器。

**当前仅完成根因定位、C产物审计和修复方向收束；没有启动恢复学习，也没有实现或验收新的独立进程执行器。** 原单次scope已消费，禁止自动重试；旧4小时许可不能继承为下一次完整4小时预算，后续有界时间和启动范围须另行具体化。默认推理保持，抖动与训练充分性结论不变。
