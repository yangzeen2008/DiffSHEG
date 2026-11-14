# C-010 v3新单次尝试：归档解包STOP，0更新；默认关闭v4兼容修订

2026-11-06。用户直接回复明确的“现在开始基于v3的新一次固定配对，两组各755次更新、总120分钟、异常即停、不自动重试”问题，授权20261106_single_v2这一新尝试。旧许可不重用，旧失败、v3默认关闭源码和原评分保留。

## 实际尝试

独立新source／plan／permit／claim和输出根已创建。控制层从含NUL修订的默认关闭v3生成，仅改变命名门、模块引用和启用标志；连接层数值代码保持。准备阶段曾将禁用backend_spec与历史激活spec直接比较而断言失败，尚未生成许可或启动owner；[准备失败源码及记录](../../logs/c010_auxiliary_pair_activation_CPU_20261106_v2/)保留。修正为仅比较非激活字段，独立设置本次启用标志、原预算和新输出根，复用内容完全相同的未运行source，不删除或覆盖文件。

[正式supervisor回执](../../logs/c010_auxiliary_pair_launch_20261106_single_v2/supervisor_result_v1.json)：owner仅启动1次，约3.688秒STOP；研究worker1次，owner约3.250秒，清理错误为空。外层记录8个PID/create-time身份、owner内3个身份均退出，外层身份另经只读复核。

资源准入与Torch导入已经通过。失败发生在原后端_install_archive向bound_sources写第一份归档源码的Path.open('xb')。已读取绑定协议及源码zip；没有构造模型或读取模型／动作／标签载荷，没有前向／loss／反向／更新／采样／风险或质量评分，事件计数均0，无新checkpoint。worker最终观察过已初始化allocator，allocated／reserved峰均为实际观察的0，不与上次未观察的null混同。清理后GPU背景为used1356／free10642 MiB，不能当启动值或训练峰值。

[消费记录](../../logs/c010_auxiliary_pair_launch_20261106_single_v2/activation_consumption_v1.json)已标记本次结束，不重试、恢复或扩步。原日志、研究根、源码和claim保留。

## 底层故障与直接证据

[worker日志](../../logs/c010_auxiliary_pair_real_20261106_single_v2/worker_output_v1.txt)显示Path.open调用io.open时携带Path._opener；Python3.9随后在_opener中调用os.open，再产生第二个open审计。第一事件已经预留create-once lease，第二事件被现有规则视为重试。

独立的[标准库观察](../../logs/c010_pathlib_single_open_CPU_20261106/double_audit_observation_v1.json)实际创建1个小型合成文件，观察到两个事件：mode='x'和mode=None、flags均34177，两次审计时文件均尚未存在。这是一次真实创建的双审计，不能通过放宽“允许覆盖或重试”来处理，也不是FM数值问题。

## 默认关闭v4修订

新增[Windows Path.open适配](../../assets/c010_windows_pathlib_single_open_v1.py)，仅Windows／Python3.9、安装当前进程IO时生效。对确切的标准WindowsPath类型，Path.open直接调用io.open，不再追加Path._opener；mode、buffering、encoding、errors、newline及O_EXCL语义保留，仍经过原open审计。自定义Path子类回退原方法。修改仅存在于该新进程内，未改Python安装、文件系统或用户配置。

默认关闭控制层v4只增加此install mixin、保留NUL mixin并更新版本引用；连接层只更新控制模块名。原OwnedTrainingIO的路径、角色、lease、create-once、额度、标签门和拒绝规则均未修改；去除兼容接线后的源码与v3一致。新控制／连接／适配三源码编译，旧v3／NUL来源摘要保留。[独立v4禁用计划](../../logs/c010_pathlib_single_open_CPU_20261106/disabled_owned_runtime_plan_v4.json)所有训练／执行标志仍false，预算、输出、许可和launcher为空，无新启动命令。

## 一次真实源码解包CPU检查

[独立探针](../../assets/probe_c010_pathlib_source_extraction_v1.py)复用已有HELLO身份绑定和有界owner保护，在新目录安装实际v4 IO；只允许原source_snapshot.zip读取，不导入Torch／NumPy／研究模型，不安装正式训练grant。

[实际回执](../../logs/c010_pathlib_source_extraction_probe_20261106_v1/owner_result_v1.json)为PASS_OWNED_SOURCE_EXTRACTION_ONLY：约0.813秒、worker返回0、清理错误为空，采样树RSS约38.684 MiB，3个记录身份全部退出。

53份真实归档源码均成功写出、与原协议SHA逐份匹配，每份只有1次创建审计。对已创建源码再开xb仍被拒，目录外写入仍被拒；文件哈希未变且反例文件未创建，2项预期拒绝单独计数。没有通过删lease、跳过审计或允许覆写解决问题，也未重跑旧9项NUL测试或模型恢复。

这只证明当前故障点和原53文件提取在修订下可运行，不认证后续归档模块导入、模型／Adam恢复、梯度或完整训练生成评分链。保留原v3 Torch导入与旧恢复证据各自范围，不拼成全流程PASS。

## 当前后续

本次v3正式尝试已结束，0更新；归档双审计故障已有默认关闭v4与针对性CPU结果，支线收束。无正式新尝试或自动重试，不复用已消费许可。若新获准固定配对，应以v4另建单次许可／输出，在原预算内记录运行事实；旧接口、设备和恢复检查无需重复。暂无A/B质量或训练充分性新证据。
