# C-010：自有进程、资源与绑定输入适配

2026-10-25。承接[成对实现](2026-10-25-c010-es-control-implementation.md)，本轮补齐新运行适配代码，并完成无模型的输入与Windows进程生命周期验证。最终状态为`OWNED_AND_INPUT_ADAPTER_CHECKS_PASS_EXECUTION_DISABLED`。**真实权重／bank内容读取、模型调用、动作生成、AD和优化器更新均为0，旧评分及实际失败结论保持。**

## 1. 新运行连接代码

新增[运行适配](../../assets/c010_es_owned_runtime_v1.py)，连接外部owner、独立watchdog、GPU worker、独立CPU scorer与既有新成对组件。代码覆盖固定种子初态与空Adam记录、头0/4/8步保存、实际场调用流水、延迟训练标签、固定8步开发捕获、CPU物理指标生产和新的成对评价封装。owner在两个工作阶段都退出且Job为空、watchdog退出后才组装运行完整性记录；异常保留部分记录，无重试、选点或续跑。

`enabled_plan()`位于`--run`、`--worker`、`--scorer`、`--watchdog`的真实入口之前；冻结协议的`execution_ready`、`execution_enabled`、训练许可仍为false。因此本轮没有启动这些真实模式，也没有改变协议SHA或以前的关闭状态。`--describe`只读元数据，已实际返回执行关闭。

这些真实模型路径目前仅完成代码连接／编译，**没有真实E9加载、GPU资源预检、全模型采样或端到端训练验证**。不得将本轮进程fixture的通过写成完整训练链已验收，更不能据此放宽质量门。

## 2. 自有Windows进程与绝对预算

新增[进程原语](../../utils/c010_es_owned_process.py)：

- 使用唯一随机命名Windows Job Object，设置最后句柄关闭时结束成员，按内核成员关系查询／终止工作进程及其后代。无按全系统进程名搜索或批量终止。
- token绑定原owner、协议SHA、随机nonce、输出目录和同一个绝对单调时钟起点。worker／scorer bootstrap先等待owner完成Job分配，再核对放行文件、祖先关系和内核成员身份，之后才允许进入模型／数据主体。
- 独立watchdog位于工作Job之外，核对原owner身份、STOP及绝对watchdog截止点；owner消失或时限到达即终止该Job。普通owner也监测Job RSS、输出／日志大小、时限及watchdog存活。
- PID身份使用Windows原生FILETIME整数。不能把相同PID但不同创建时刻的进程当作原进程；实际终止仍通过自有Job或原Popen句柄。
- GPU worker每个调用仍检查绝对时限和STOP；较重的进程树／目录采样按0.25秒节流，父owner采样约0.1秒。GPU allocator上限仍由worker检查。真实硬件读数本轮未探测。
- JSON在同目录临时文件完整写入、flush/fsync后原子发布，目标已存在即拒绝；输出统计拒绝symlink／junction，不穿出自有目录。

沿用协议的192,000次总场上限、每组8步和4小时owner停止上限，不改变旧driver数值预算或质量逻辑。新代码没有调用旧`runner.py --mode eval`。

## 3. 本机启动器问题：失败证据保留，按实际解释器修复

首次正常fixture被身份握手拒绝，工作进程退出，Job记录为空。起初将问题归因为浮点创建时间差异过早；第二次改为原生整数后仍失败。第三次保存双侧身份，得到直接证据：owner记录的启动器PID为19436，bootstrap实际解释器PID为22252；nonce及owner一致。**核心是本机Windows虚拟环境启动器与实际解释器不是同一个进程**，不是已证明的浮点精度根因。

本机元数据确认`.venv/Scripts/python.exe`的基础解释器位于`C:/Users/yangz/AppData/Local/Programs/Python/Python39/python.exe`。新`python_command()`直接使用基础解释器，`-S`关闭基础site自动加载，再显式接入本仓库虚拟环境的site-packages及正常pth配置，避免启动器PID和Job分配竞态。正常fixture最终验证**Popen记录PID与实际bootstrap PID完全相同**，且bootstrap自身处于已分配的Job中；后代继承Job归属。

保留最初失败、revision2、revision3的stderr及owner记录；没有为通过而放宽身份判断。revision4首次通过23项检查。revision5新增关闭Job验证时，测试错误地要求退出码必须非0；Windows实际关闭Job可返回0。最终改为验证原身份消失、30秒等待进程立即被回收，而非依赖退出码，revision6的27项通过。先前结果未覆盖，最终源码以revision6绑定为准。

## 4. 条件输入与延迟标签

新增[输入适配](../../utils/c010_es_bound_inputs.py)：

- 条件文件被限制在已开放generation根目录，以固定大小及SHA验证；NPZ头与数值从**同一份已验证bytes**解析，禁止新增target／统计成员。返回原音频／HuBERT／人物／长度条件及固定PE，不把标签送入生成。
- 训练／监测标签回调绑定当前task对象，只能在3200次双轨前向后消费一次。调用位置仍由原pair保证两次完整`run()`返回后才读取；单看计数不冒称时序证明。实际pair种子与旧feature／label查找种子分别记录。
- CPU评分标签只允许固定已开放source/seed，文件内容、身份及角色匹配后返回。错误角色目录、大小、hash、截断、任务替换或重复读取均拒绝。
- 未来父模型加载从旧绑定config还原原E9配置，stream校验checkpoint，加载独立双父模型后核对状态SHA并再次校验文件。此函数本轮**没有执行**；没有读取真实checkpoint字节。

输入测试只新建小型假JSON和全零音频／HuBERT条件NPZ，目标只是一段明确的路由测试字符串，没有真实动作数组。未访问原bank内容或sealed输出。

## 5. 最终离线与无模型进程验证

[新验证脚本](../../assets/verify_c010_es_owned_adapter_v1.py)的[revision6结果](../../logs/c010_es_owned_adapter_20261025/revision6/offline_review_v1.json)为 **27项通过**，没有重跑旧接口、模型VJP或真实成本探针。

其中5项直接使用本机Windows Job和只等待／写标记的隐藏进程：

1. bootstrap确认自身Job归属，正常退出并回收，Popen PID等于实际解释器PID。
2. 等待进程超过短fixture截止点后被自有监护停止并回收。
3. 根进程退出但留下等待后代时，识别不完整并终止Job内后代。
4. owner不执行工作时限检查时，独立watchdog按原绝对截止点终止自有等待进程。
5. 最后Job句柄关闭后，等待进程身份消失并立即回收。

测试实际资源规模是几个短时无模型进程，不是192,000次模拟调用或一次真实训练预算。最终断言所观测fixture子进程均已退出，CUDA未初始化，无models／trainers／datasets包加载。其余检查覆盖绑定输入拒绝路径、条件与标签隔离、两类种子记录、原子发布不覆盖及输出超限在启动前拒绝。

旧科学源、原质量门及论文hash保持。工作台的既有“致谢”缺章与30项开放任务不在此轮范围。证据与代码绑定见[最终交接](../../logs/c010_es_owned_adapter_20261025/final_handoff_v1.json)。当前适配代码已具备，但真实训练链和质量仍未验证；执行继续关闭，没有训练排队动作。
