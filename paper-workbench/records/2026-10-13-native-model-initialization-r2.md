# 真实模型构造、E9读取与encoder复核超时

日期：2026-10-13；E-242；D-196；R-2026-10-13-085。

按真实正常路径优先推进，已修两处实际入口问题：代码对象marshal字节误拒（E239），以及parent CLI未加载Gate/令牌就run（E241）。五个真实加载端与操作器两项真实raw-loader检查均通过，mock callbacks=0；保留的54+12仅作原入口兼容重验，没有扩展新的模拟异常套件。前轮[E240父进程入口失败](2026-10-13-native-model-initialization.md)与所属CPU进程回收证据冻结保留。

## 本次真实到达的位置

实际outer、parent PID17428、worker PID24804运行。材料捕获48.6888206秒、初始化前材料复核47.9283729秒、条件bank解码9.2279411秒、模型材料读取24.9732494秒均有BEFORE/AFTER原QPC端点。真实GPU目标验证完成，Torch导入4.434745秒、推理源码导入4.7284527秒、真实encoder构造0.7664385秒、E9 checkpoint读取0.2351615秒均返回。这次已实际进入框架、设备和模型构造，不再停在CPU替身或缺令牌入口。

checkpoint_encoder_hash只有BEFORE没有AFTER，随后原gate期限拒绝。outer自己的观察232.3015321秒不包含此前同owner的准备阶段，不能以小于240秒认为期限被错误触发。模型state_dict加载、完整只读/权重等价检查、模型GPU迁移和正常关闭未完成，不能宣称模型初始化成功。

整体FAILED_BOUND_NATIVE_INIT_OPERATOR，原Native为FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT。首因Original gate deadline remains live，科学forward计数在原Native actual中为null，缺worker_done/parent_done；没有完整梯度、采样或质量结果，不用预设0字段代替实测终态。原件：[原生实际结果](../../logs/e241_native_entry_candidate_20261013/actual_outcome_v1.json)、[worker阶段日志](../../logs/e241_native_entry_candidate_20261013/worker_stderr_v1.txt)、[操作器结果](../../logs/e242_parent_cli_native_init_20261013/actual_outcome_v1.json)。

## 回收事实及限制

Job查询为空，checked Job CloseHandle返回成功；原Popen物理关闭检查未通过，WaitForSingleObject零超时返回258，close_attempted=false，不能将此次完整回收协议判为PASS。后续只读Win32_Process查询owner34316、parent17428、worker24804均无匹配进程，说明查询时这些所属进程已不存在；它不是原两秒窗口内Popen关闭的补证，也不升级旧actual的physical_cleanup_verified=false。所属进程未继续运行，旧失败和关闭次因完整保存。

## 定位检查开销

独立[CPU raw读取基线](../../logs/e242_checkpoint_io_baseline_20261013.json)只读取同一份1,878,148,394字节E9 checkpoint，不解码、不导入Torch、不运行GPU，完整SHA7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9与原inode/id5相同；1792个1MiB块合计1.4202132秒，原30秒CPU观察上限内。它与48.69秒material_capture覆盖范围不同，不能直接当同条件速度比。

源码核对显示：原材料循环每块前后调用完整native check；encoder每个Tensor的detach/cpu/contiguous/numpy/bytes/SHA动作前后也调用完整native check。每次包含完整源/runtime身份计划、owner/worker映像与argv、Job、QPC及诊断receipt。原期限内大量时间花在这些重复检查上，是当前需要优化的明确路径；没有导出的完整guard时间账，尚不能给出各子检查的实测占比。

下一步保持deadline、STOP、RSS/CUDA cap及原预算，完整身份/源码校验保留在入口与关键动作边界；块读取和Tensor哈希内部采用有界轻量预算检查，避免重复重建全部观察。不改哈希算法、目标encoder SHA、容差、材料或240秒期限，不增加新的模拟异常套件。本轮不再做新的模型尝试。

## 保全及论文边界

82当前核心源码、Native76、H1335/raw/id5以及E238/E240失败原件保持；操作器两源码另行绑定。正式正文保持88,504字节/SHA35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a。owner900/diagnostic240/outer270/cleanup2、source128/1MiB/16MiB、Native32MiB加1MiB保留不变。

本轮为作者自检，independent_review=false，不冒称独立复核。真实构造和权重文件读取是工程进展；模型初始化终态仍FAIL，25/50 GPU成本与完整50步reference未取得，quality NOT_EVALUATED、formal NOT_SET、完整梯度0/2、训练NO_GO。中间[E239真实加载修复](2026-10-13-stable-native-loaders.md)与[E241 CLI握手修复](2026-10-13-parent-cli-handshake.md)单独保留。


工作台update/status/check --strict各一次，退出码0/0/1，原stdout/stderr、Base64、长度与SHA保存于[工作台回执](../../logs/e242_parent_cli_native_init_20261013/workbench_check_v1.json)。27开放/219完成、304份Markdown、正文标记0、断链0；strict仅列缺致谢与27开放任务。生成器未改，总览首条在命令后按当前真实负结果校正；八份最终文档绑定，自检明确不独立，未重跑CLI。
