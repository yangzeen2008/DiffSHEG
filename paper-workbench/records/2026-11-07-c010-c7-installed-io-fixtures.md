# C-010 C7已安装Python IO集成验证：三角色通过，真实运行仍未准入

2026-11-07。承接[C7源码角色链](2026-11-07-c010-c7-owned-source-chain.md)，本轮只补齐新C7私有命名空间的文件权限实测。状态 **C7_INSTALLED_PYTHON_IO_FIXTURES_PASS_NOT_RUNTIME_ADMISSION**。三个隔离Python测试进程各安装一次实际RuntimeIO，共29项检查通过；没有启动研究owner／Context、后端、模型、训练、生成、风险计算或质量评价器。

## 本轮新增证据

使用[独立验证脚本](../../assets/verify_c010_c7_installed_io_v1.py)，每个进程限时25秒、不自动重试、不允许进程内导入torch／numpy／models／trainers／datasets或创建后代进程。测试读取新禁用蓝图及旧参考声明JSON；不读取旧checkpoint、标签、capture或评分bundle载荷，不运行旧控制套件。

| 安装角色 | 检查数 | 本次实际结果 |
| --- | ---: | --- |
| worker | 12 | C7生成提交前，合成标签读取和风险文件写入被拒；十个C7合成capture中一份声明SHA错误时仍不解锁，全部当前文件SHA匹配后解锁；风险014允许、015拒绝；评分写入拒绝；已封存capture重开拒绝 |
| physical_scorer | 9 | attach实际读取并核对绑定的generation_complete及十个当前capture后，只允许指定C7样例的指标路径；其他C7样例、标签读取和评价输出拒绝 |
| decision_consumer | 8 | attach通过后，C7/E9、C7/A、C7/B三组比较路径可写；旧B/A比较路径及指标写入拒绝 |

三角色均实际调用新C7公开owner、公开child和私有child关闭入口，得到预期拒绝；均拒绝A_nine、B_four写入。每个安装策略包含242个声明路径。旧ARMS／TRACKS注册表保持。三个进程均返回0，共16个预期权限拒绝，无意外失败。

worker策略的C7屏障仍调用旧30＋当前10的匹配验证，并核验当前十个文件SHA；本轮没有增加一组旧声明屏障单元测试，也不把参考30声明当新生成。继承代码的部分拒绝文本仍写all30，实际使用的是C7匹配40屏障；旧源码未修改。

## 合成内容与隔离范围

文件扩展名npz仅用于触发真实策略的载荷分支，内容是明确标记的短ASCII测试字节，**不是有效动作数组、标签或新C7结果**。写入的指标／比较JSON也只含synthetic_IO_fixture_not_quality标记，不含数值指标或质量判定。没有数组解码、checkpoint序列化、风险摘要或评价器调用。

测试协调进程创建独立fixture nonce／摘要及最小manifest，通过真实父子PID／创建时间绑定安装IO。它们只服务本次IO fixture：没有新训练permit、研究运行root、启动身份或模型授权；真实[最终禁用蓝图](../../logs/c010_C7_source_chain_CPU_20261107_v1/source_chain_blueprint_final_v1.json)及其全部源码绑定保持原哈希，全部研究执行／训练／评价／就绪标志保持false。

进程结束后Python审计hook、Path.open兼容补丁和缓存环境随测试进程退出；没有修改用户全局配置。三个fixture目录均在logs下保留，名称为c010_C7_IO_fixture_20261107_v1_worker、physical_scorer、decision_consumer；所有合成文件与拒绝后的状态保留，不删除或重试。它们不加入研究输入清单、质量消费者或训练队列。

## 仍未解决的缺口

本轮证明的是新C7文件路径、角色和生成后开放顺序在**已安装Python策略**下可工作。Python审计hook不是OS沙箱；没有验收原生写入、全进程全局配额、实际owner握手／独立watchdog／STOP及后代清理，也没有验证真实C7状态恢复、七项损失图或质量收益。

当前下一缺口是C7真实模型状态／损失图的零更新验证，以及研究owner的完整运行验收；这两者尚未执行，不得将本轮IO通过当训练准入。保持暂不追加训练，不重复旧恢复／物理评分／接口套件，不自动增加D组、预算或重试。源码链与原完整质量门、旧A/B收益及退化、默认推理和v3稿均保持。

[验证范围及输入绑定](../../logs/c010_C7_IO_runtime_CPU_20261107_v1/scope_v1.json) · [三角色完成回执](../../logs/c010_C7_IO_runtime_CPU_20261107_v1/completion_v1.json)。本轮模型调用0、VJP0、参数更新0、新动作生成0、新风险值0、新质量评分0；三个进程仅为IO合成测试。
