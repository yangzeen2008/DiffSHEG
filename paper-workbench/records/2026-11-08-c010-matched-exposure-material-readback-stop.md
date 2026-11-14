# 匹配曝光：材料准备真实 STOP 与定向读回修复

本轮接续[已冻结因果设计](2026-11-08-c010-matched-exposure-causal-design-review.md)，未发行新研究合同、未启动训练。唯一真实材料尝试 v1 已 STOP；本轮未再次激活材料或模型 worker。正式训练及完整评价仍属于同一个待完成实施单元。

## 事实及直接原因

远端 `c010_matched_exposure_materials_real_LAN_20261108_once_v1` 在独占写入 `Expose88.npz` 后，首次 `np.load` 读回被自身 open 审计拒绝：`Unbound project read`。规则允许写，却没有授权读回成功创建的文件。随后 E9 基线复制的 SHA 读回也会遇到同一缺口。此故障发生在材料准备，不是科学质量门负结果。

材料角色按声明解码原 features/labels 的 11 个成员、18,295,536 字节，覆盖各包原 100 行；不是训练角色仅四窗读取。`banks_completed=0` 表示没有通过读回认证的 bank，不能据此声称没有写文件。Expose88 部分文件保留、未认证，Expose99 和 E9 基线材料尚未完成。未读模型、未调用 GPU/前向/VJP/更新/生成或评分；本次新增动作质量证据为零。原 I/AT 的真实质量证据与历史 neural 最终 RNG/flags UNKNOWN 保持。

worker 原耗时 0.9529999999795109 秒，owner 1.4789781 秒；原生退出 1，无 owner 资源停止。worker 峰值 RSS 53,186,560 字节；owner 稀疏树采样 39,280,640 字节，不能替代 worker 峰值。所有 family 当时观测 18,815,577,116 字节，未超原 32 GiB，非瞬时硬隔离认证。

63 份绑定输入末尾完整 SHA/大小均一致。owner 275432/1794119581.8708386、launcher 276960/2026-11-08T06:33:02.9582599Z、worker 283000/1794119582.9694839 均独立按创建时间核对退出；本地 controller 32104/1794119581.9957268 也退出。原 STOP、claim、partial、输入和 v1 源码不改。

## 具体修复及验证范围

新独立 v2 只修材料 IO 和本次身份/累计预算接续：先以 `xb` 成功写完并关闭，再把精确路径登记到本进程 produced 集合；只有指定的当前输出且已登记才可读回。输出路径由固定十个 E9 case 与十五个风险分片白名单构成，不开放整个输出根。写入必须带 O_EXCL 且不得截断；Windows 同一次打开的双审计不会额外消费 lease。原组装、原统计、数据校验与复制数学函数体经 AST 核对不变，v1 原 SHA 不变。没有扩大训练角色权限。

一个真实 stdlib 假文件 actor 完成 13 项定向检查：成功 bank/基线读回、未登记读回拒绝、旧输出及未知项目输入拒绝、未知基线路径读写拒绝、覆盖及独占重试拒绝、双审计不发读权限等。无 NumPy/Torch/真实数组。actor 原生完成；外层误把 Windows venv launcher 身份等同于 actor 而断言失败，原 stdout 与 observer STOP 保留。未重跑 actor；只从已有 stdout 取 actor 10640/1794119996.4163263，独立确认该创建身份退出。外层 launcher 的创建身份未在断言前留存，保持 NOT_RETAINED，不冒充独立身份认证；已观察 native exit 0。

v2 owner 脚本仅独立路径变化，与旧已解析脚本逐字归一核对；worker/controller 编译通过。一次静态检查发现生成脚本仍引用旧 plan/root，已在未激活的 v2 修正，修订前 plan 保留；未运行第二个真实材料 worker。上述均非动作质量或研究准入证据，不重跑旧 suite、模型恢复、运输或合成 bank 检查。

## 累计预算与唯一下一步

原材料 cap 900 秒不重授。v1 控制准备 1.566608800005355 加包含原 owner/下载回执/退出探针的 wall 3.5320000000065193，共 **5.098608800011874 秒**，内部阶段不重复相加。进一步保守扣掉原 STOP 状态写入至本次修复冻结的完整墙钟 **615.2555704116821 秒**，包含诊断、假文件控制和实现；不再额外扣其嵌套检查。累计 **620.354179211694 秒**，余 **279.64582078830597 秒**。冻结时间及原始 float 见 v2 plan。新 controller 在传输及激活前保留 210 秒给原有界 owner/读回，未满足累计余量则 STOP。

研究 7200 秒仍是未发行提案，研究时钟未启动；旧 3 小时任务余额没有结转。每臂 30 更新、双噪声 I、16 曝光/112 共同背景、完整原评价及 E9 携入证据门均不变。训练角色隔离、混合 provider、短程真实训练接线、完整评价携入与终态仍待完成，不能称整个实验可启动。

唯一下一步：后续轮直接执行新 `tools/lan-training-setup/Prepare-Matched-Exposure-Materials-v2.py` 一次，接在同一 900 秒累计额度内；若新 claim/session 已存在仅续接，不重复入口。只传新 worker、plan 和 launch，复用已在远端的原 helper。成功后继续同一完整实施/准入单元；全部冻结科学和运行条件成立才发行独立研究合同并执行，不再索取人工开始口令。本轮真实失败不重试，真实失败继续保留实际/未知计数和耗时。

本轮减少的不确定性是材料失败的直接原因及最小 IO 修复边界；没有减少“曝光是否能同时改善幅度与姿态”的科学不确定性。该假说尚未受此次工程故障检验。

证据：`logs/c010_matched_exposure_materials_CPU_20261108_v1/final_state.json`、`remote_STOP.json`、`input_final_SHA.json`、`independent_exit_readback.json`；`logs/c010_matched_exposure_materials_CPU_20261108_v2/continuation_preparation.json`、`directed_io_control_result.json`、`directed_observer_STOP.json`、`plan.json`。远端固定主机、原资源门、旧证据、默认推理和 Git 边界保持。
