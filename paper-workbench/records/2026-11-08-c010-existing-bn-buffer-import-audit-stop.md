# BN缓冲读回：导入期IO拒绝，尚无缓冲数值证据

2026-11-08。按[源码通路审查及冻结范围](2026-11-08-c010-nonparameter-state-channel-source-audit.md)，新独立角色在指定LAN实际启动一次。原[STOP](../../logs/c010_existing_bn_buffer_identity_CPU_20261108_v1/remote_STOP.json)、[直接stderr](../../logs/c010_existing_bn_buffer_identity_CPU_20261108_v1/role.stderr.txt)、[owner原生退出](../../logs/c010_existing_bn_buffer_identity_CPU_20261108_v1/native_exit.json)及全部源码/claim保留。不复用身份或原样重启。

**运行在导入Torch期间遇到`No unbound project reads`。未开始认证三个checkpoint、未反序列化checkpoint或读取BN张量；“两候选四个运行统计是否相同”仍UNKNOWN。** 已知直接停止条件是文件读取授权断言；具体被拒绝路径及原始导入调用栈没有落盘，暂不能认证哪个叶子触发，也不能把猜测的“读取自身源码”写成原因或据此扩大权限。

本轮减少的是执行可行性不确定性：当前纯JSON角色的library读范围不能直接假定覆盖Torch导入路径。它没有减少BN数值差异或质量主因的不确定性；不得把这次工程STOP包装成假说反驳、质量退化或CPU通路里程碑。

## 事实与未知

- worker完成checkpoint列表为空，selected_BN_tensor_payload_bytes=0、metadata_accounting为空；input_final_SHA对三端点均为match=null，整体match=false。opaque_input_hash_bytes=5560来自小helper的两次认证，不是三个权重文件的认证。本轮没有重读它们的GB文件或数组。
- NumPy导入已进入，Torch导入未成功返回；完整API guard安装在Torch import之后，未到达。raw `model_calls/GPU_calls/VJP/updates/generation/quality_scores=0`保持原样，但不能把手工字段倒写成导入期GPU/库API的全面计数认证。audit记录forbidden_attempts=3、null_device_opens=3，未保存三次拒绝的事件名/参数，具体类型UNKNOWN。角色控制流没有进入任何模型构造、训练、生成或评分入口。
- 当前state_restoration=null，host快照尚未建立；当前导入角色的Torch/NumPy最终RNG/flags为UNKNOWN，不借代码finally或未来成功补填。历史neural/强停CPU UNKNOWN、自然度NOT_MEASURED、协调NOT_ESTABLISHED和原完整NO_GO均保持。
- worker实际0.9060000000754371秒，owner1.3239518秒；控制端从执行命令到传回/独立退出观察的保守研究上界3.42200000000048秒。准备及小文件传输另1.7349999999996726秒。compile三新文件及实际PS解析通过，只是必要执行检查，没有本机Torch smoke或旧suite重跑。
- owner原生退出1、stop_reason=null，表示worker返回失败、owner没有另外触发资源deadline；不是成功。观测worker RSS344453120、supervisor tree332578816、合计named22636184970字节；采样点不同，不混成同刻值或OS硬隔离保证。
- owner266216/1794137705.4002397、launcher264484/2026-11-08T11:35:06.5008669Z、worker273128/1794137706.5133128三个创建身份由独立probe确认退出。probe279012自身身份由命令发出且SSH原生0，未额外声称二层独立查询。controller26812/1794137703.46071独立创建身份复核已退出、原生命令1。

本有界单元原CPU60/owner90/准备120不重新签发；CPU累计0.9060000000754371，剩59.09399999992456秒；研究/owner保守累计3.42200000000048，剩86.57799999999952秒；准备余118.26500000000033秒。原float均保存于[累计账](../../logs/c010_existing_bn_buffer_identity_CPU_20261108_v1/final_state.json)，不借旧7200/4200/三小时余额。原32GiB及更严2GiB/标量1MiB门不变。

## 唯一下一步

先取得精确拒绝路径及原始结构化调用栈，再决定最小修复；没有此证据，不发行正式buffer读回v2。下一单元是独立的**导入拒绝诊断**，最多worker10秒/owner15秒、准备传输30秒，实际消耗继续扣同一60/90/120余额；不新授预算。保持原读取拒绝策略，新增落盘路径/模式/flags、事件顺序及异常帧filename/function/lineno，避免traceback格式化再次读源码。只导入原NumPy/Torch，不读三个checkpoint、不构造模型/优化器、无GPU调用或新质量测量；导入失败而成功捕获证据不叫运行态/质量通过。

如可由已安装库的精确源码在不导入的情况下定位，也应优先采用；不得猜测添加整个项目或整个.lan-runtime白名单、关闭审计、重装环境或重跑旧模型smoke。诊断只为解决本次具体拒绝，不扩展兼容性矩阵。取得直接原因并完成受影响必要验证后，后续轮才允许独立有界接续正式缓冲读回；旧STOP/root/源码/claim/null保持。当前没有新诊断或新缓冲读角色在运行。
