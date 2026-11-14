# LAN下载预算STOP与本机独立接续

本轮实际运行同一远端v5准备710.281秒后提前停止：torch3272956917字节包在12:55:03Z仅下载182714368字节，明显不足以在原准备余额内完成整套环境及输入迁移。这里只据已观察吞吐作有界退出决定，不保证未来带宽。cuda_stack原生退出-1是本轮主动停止所属pip的结果；不是模型失败或数值问题。旧源码、claim、日志、未完成下载及全部STOP保持。

远端既有venv核验成功，仍只有pip25.1.1、setuptools60.2.0、wheel0.45.1。Torch安装、输入迁移、模型/前向/VJP/更新/生成/评分和质量证据增量均0。网卡1Gbps；控制端与远端小范围下载仅用于定位速率，未取得完整wheel，不冒充全文件SHA认证。不增加LAN v6、不更改DNS/代理/TLS，不与本机重复执行。详见logs/c010_lan_environment_migration_20261107_v5/下preparation_result.json、early_budget_stop_intent.json、early_budget_stop_ack.json、download_rate_observation.json及三份small_range_rate记录。

停止前严格匹配PID269224、创建时间2026-11-07T12:47:32.0506260Z和所属pip命令后结束该下载；外层继续正常清理并发布STOP。独立final_exit_readback.json于13:17:24Z确认三登记软件身份、外层owner282768及预检275536的PID均已不存在，未补杀其它进程。active_session.json已改为STOP_SESSION_EXITED，控制会话53881退出1；所有控制临时文件在退出及SHA匹配后清理，旧软件/部分下载保留。极短核验进程在CIM观察前退出仍按原记录表述。

13:03:22.767Z本机真实复核RTX4070 SUPER空闲10356MiB，高于原10240门槛；可用RAM17704034304字节、F盘305576439808字节均达标。记录于local_fallback_resource_observation.json。这是外部资源改变，不能倒写原预检STOP，也不保证下次准入；余量只有116MiB，下次claim必须重新执行原门。未关闭用户应用、降低门槛或扩容。

因此回到已通过真实最小学习验收的本机Python3.9.13/torch2.1.0+cu121原平台，避免远端环境迁移及平台变化；无需重跑模型smoke或旧接口。独立assets/c010_antithetic_full_pair_once_v2.py与cpu_entry_v2仅改变新根/入口/预算账，原59研究源码逐项SHA保持，共61绑定。原训练、评价、损失、日程、数据、e014、全部质量代价门与资源上限不变。

六次实际尝试耗时0.125+2.875+17.938+0.453+20.422+710.281=752.094秒，六份原STOP回执以路径/字节/SHA绑定budget_carry_v2.json。总执行余额10047.906秒。新owner将会计起点回溯752.094秒，使原10800与setup900绝对截止自然扣除旧账；真实进程创建时间与本次发行时间仍为当前，不伪造身份。准备保守余额147.906秒（连最初0.125正式预检也记入900，因此比单算准备的148.031更严），各2700训练/4200评价/300清理均不增加。

必要新增CPU验证local_reentry_CPU_result.json通过：六份STOP账、余额拒绝反例、新路径与全部61来源绑定；科学元数据七组相等；19个旧函数/类AST完全相等；owner去除声明过的会计差异后AST相等。此为纯stdlib范围/截止控制，不是神经执行或质量验收。首个浮点精确比较断言与tuple反编译字符串fixture断言STOP分别保留；修正为三位余额比较和结构AST比较后只完成受影响控制，未重跑旧套件。Torch/NumPy/载荷/真实研究进程均0。

当前为READY_LOCAL_FULL_PAIR_V2_WITH_CUMULATIVE_BUDGET。正式once_v2根不存在、无新claim/owner/grant。根据真实失败后下一轮独立接续规则，本轮不再发起第二个真实尝试。后续heartbeat仅执行已授权的同一科学任务：

```
.venv\Scripts\python.exe -B -X utf8 assets\c010_antithetic_full_pair_once_v2.py --owner logs\c010_antithetic_full_pair_execution_CPU_20261107_v2\start_AUTHORIZED_v2.json
```

不再询问口令，不再准备接口、源码审计、旧CPU套件或smoke。若存在同一运行只接续；原门预检失败也消费新claim，不原样重试，按真实日志/条件变化处理。原v1停止和已消费身份保持。此次减少了远端慢下载的可行性不确定性，确认本机资源变化并实现不重授预算的独立执行入口；仍没有新增研究质量证据。
