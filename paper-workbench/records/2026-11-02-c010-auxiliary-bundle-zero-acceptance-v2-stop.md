# C-010：v2真实零更新验收在YAPF缓存初始化处STOP

本轮按[修复版固定方案](2026-11-02-c010-auxiliary-bundle-owned-temp-fix.md)启动了**一次v2独立owner/worker**。SciPy临时目录阻塞已越过，但导入归档trainer依赖时，YAPF显式向用户语法缓存目录创建文件，被目录外写入限制拒绝。结果仍为技术STOP；**父模型构造/恢复未到达，实际前向、loss图、反向/VJP、更新、采样、评分与checkpoint写入均0，真实载荷打开列表为空。** 本轮未重试。

## 本次阻塞及与v1的区别

[完整输出](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v2/worker_output_v1.txt)中的主链路为：

归档trainer → datasets.__init__/dataloader → mmcv.runner → mmcv.utils.config → yapf → yapf_third_party._ylib2to3.pygram → driver.load_grammar → grammar.dump → tempfile.NamedTemporaryFile(dir=显式缓存目录) → 写入拒绝。

本次记录到具体目标：

`C:\Users\yangz\AppData\Local\Google\YAPF\Cache\0.43.0\Grammar-py3.9.13.final.0ixdaoqh1.pickle`

只读检查本机依赖源码确认，driver._generate_pickle_name调用platformdirs.user_cache_dir(appname='YAPF', appauthor='Google', version=yapf_version)，grammar.dump随后用目标目录作为NamedTemporaryFile的显式dir。**显式dir覆盖默认临时目录选择**，因此不是TMPDIR/TEMP/TMP修复失效；不能靠再次设置TEMP解决。此次没有修改.venv、YAPF或platformdirs源码，也没有放开用户缓存目录写入。

另有实际隔离边界需要诚实保留：driver在文件创建前调用了parent.mkdir(parents=True, exist_ok=True)，现有audit只限制open，没有同等检查mkdir/rename/unlink。目标0.43.0目录的只读元数据显示创建于2026-02-08、最后写入于2026-10-21，早于本轮，不能说是这次新建；文件创建被拦下。但此次没有目录级事件日志，不能据此认证整个依赖链没有其它目录变动。没有删除或清理已有系统缓存。下一版应补齐对这些文件系统变更的受控路径检查，而不是把当前API称为OS沙箱。

## 实际调用和清理

| 项目 | 本轮v2实际 |
|---|---:|
| owner / worker启动 | 各1次 |
| 原归档Python源码提取/hash匹配 | 53份 |
| 模型根前向 / loss图 | 0 / 0 |
| 反向、VJP、优化器更新 | 全0 |
| 采样、评分、checkpoint写入 | 全0 |
| 真实权重/数组载荷打开 | 0，worker记录列表为空 |
| 自动重试 / 原套件重跑 | 0 / 0 |

[worker收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v2/worker_result_v1.json)记录8.000秒、正确的受控temporary路径和上述拒绝目标；[owner收据](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v2/owner_result_v1.json)记录约9.281秒、child_returncode=1。本次Python命令墙时约9.81秒。v1和v2累计为两次不同版本的技术验收尝试，累计真实模型前向和更新仍均0，不是两次模型质量失败。

三个按PID与创建时间绑定的本次进程均已退出。后续只读检查发现PID3464已被别的进程复用，创建时间不符，未触碰该无关进程；8760、13868已不存在。GPU查询已用1102 MiB、空闲10896 MiB，仍是约1.1 GiB背景占用。worker已初始化CUDA RNG但未恢复模型；未保存精确RSS/CUDA峰值，不补造数字。

原v1失败、v2准备/CPU探测、两个入口、真实后端、禁用训练规格与冻结产物hash保持。v2 owner_token、输出、结果和STOP_REQUESTED完整保留；本目录无新增模型/动作NPY、NPZ、TAR、PT、PTH产物。更新/反向等动态trap尚未安装到后续阶段，故不能把初始化STOP当作那些trap已经实测通过。

## 下一范围

真实恢复、RNG往返、原九项值一致性与四项选择仍**未评价**。本次只证明默认临时目录修复已使导入链进一步前进，并定位了新的显式缓存路径；没有关于FM抖动或目标组合的新科学结论。

下一非训练项只准备**第三方缓存的进程内受控路由及完整归档依赖链CPU导入检查**：优先处理已确认的YAPF/platformdirs缓存，保留已修复临时目录，补齐mkdir/rename/unlink等路径边界。不修改持久系统环境、不编辑依赖包、不扩大目录权限、不删除已有缓存。先用不构造模型/不恢复权重的CPU导入检查收束依赖初始化问题，再考虑新的真实验收；本轮不修后重跑v2、不自动执行第三次模型验收，不追加训练或质量面板。

[失败分析及保留绑定](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v2/failure_analysis_v1.json)、[最终交接](../../logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v2/final_handoff_v1.json)。
