# E164：本地输出梯度隔离、布局分析与VJP路径对照设计

记录：R-2026-10-11-005；关联E-164、D-116。**CPU_OBSERVED_GPU_CONTROLS_PROPOSED_NOT_EXECUTABLE**：依据用户改为本地继续推进的要求，在`F:\study\DiffSHEG`完成已有review的名称布局分析、已保存输出的CPU目标梯度隔离和下一版对照协议设计。本轮未连接服务器、加载E9/网络、读取旧raw参数梯度、调用神经场、更新优化器或执行GPU阶段。[R003真实GPU负结果](2026-10-11-component-diagnostic-target-execution.md)与[R004轻量CPU迁移](2026-10-11-component-diagnostic-cpu-migration.md)保持历史身份；110份E163冻结资产及9份历史基线SHA保持，论文正文不改。E163原科学门仍FAIL，旧完整两例仍0/2，quality NOT_EVALUATED、training未授权。

## 已有review的名称布局分析

[最终layout v2](../../logs/e163_vjp_path_local_20261011/layout_triage_v2.json)只读取9125997字节的独立review及冻结参数描述，按参数名称的branch/block/group汇总既有计数与记录样本，不重新计算156M原始梯度。552参数、156042224坐标、154961失败坐标/416参数与原review一致；这是一份布局与计数复核，不能把某组失败较多解释为该组operator造成错误。

| 参数名称分组 | 参数数 | 坐标数 | 失败参数数 | 失败坐标数 |
|---|---:|---:|---:|---:|
| time_embed | 4 | 5246976 | 2 | 66 |
| encoder_aud | 24 | 1395712 | 11 | 580 |
| encoder_exp | 262 | 74421299 | 186 | 51712 |
| encoder_ges | 262 | 74978237 | 217 | 102603 |
| 合计 | 552 | 156042224 | 416 | 154961 |

工具内部含输出耗时0.219秒，父命令0.3761891秒；30秒为共享的协作deadline，没有操作系统硬wall/RSS或进程树强停证明。[v2执行回执](../../logs/e163_vjp_path_local_20261011/execution_receipt_v2.json)记录17项CPU测试通过。初版v1及其回执保留；v2修正私有只读validator与外层工具使用同一30秒计时预算，避免validator在parse后重新开始计时。v1/v2数值汇总相等，修正没有改变既有科学结果或冻结helper源码。

## 已保存输出的CPU目标梯度隔离

[CPU输出梯度报告](../../logs/e163_vjp_path_local_20261011/output_cotangent_cpu_v1.json)以两份同SHA的`float32[1,60,192]` paired generated NPY为新CPU叶点，使用冻结开放bank的`gt_normalized[0,0:60]`与aa/face统计、cold_start、dt=1/15及amplitude_block_frames=10。没有使用bank内34帧CFM窗口标签作为目标。四份公式/依赖源码按冻结原字节在私有模块中执行，局部导入映射绕过datasets包的eager数据集依赖，不改共享模块或研究源码。

本轮共10次输出VJP：combined两次及八个未加权端点各一次；全11520输出坐标完成。combined重复位级相同。八项按原CPU顺序`clone().mul_(.125)`、`add_(q_i,alpha=.125)`组合后，与combined在原参考方向的float32数值门下**0坐标超限**，但8876坐标位级不同，最大绝对差0.0006103515625；不能把数值通过写成位级等价。这里1/8仍为工程系数，不是训练lambda。

[独立小数组/JSON关联回执](../../logs/e163_vjp_path_local_20261011/cpu_artifact_join_receipt_v1.json)核验新NPZ的11个map、每map11520坐标及SHA：八端点、combined两次和派生ordered sum；使用小数组独立重放原序组合，位级复现保存的reference，combined重复相等，0超门/8876位级差与报告一致。它还独立核对上表四分支源计数。此处没有重读E163的7.55GB归档或552参数对应的6624份raw梯度数组。

| 本地执行成本与限制 | 实际范围 |
|---|---|
| CPU worker | 1.813秒；peak RSS509026304字节；Torch2.1.0+cu121，CUDA未初始化 |
| 父命令含清理 | 2.359秒；exit0，parent_timeout=false，worker_reaped=true |
| worker资源配置 | 协作wall60秒/RSS2GiB；不是Windows硬RSS限制 |
| 父监督配置 | 75秒direct Python child timeout，持有Popen身份；worker禁止派生子进程；不是pidfd或完整进程树硬监督验收 |
| 研究执行 | 0模型参数VJP、0场调用、无checkpoint/网络/优化器、0更新、GPU未使用 |

[执行回执](../../logs/e163_vjp_path_local_20261011/output_cotangent_cpu_v1_execution_receipt.json)与[10项CPU控制测试回执](../../logs/e163_vjp_path_local_20261011/output_cotangent_cpu_checks_v1_receipt.json)区分了实际小数组阳性运行与合成/负控制。CPU scalar losses可能与此前GPU值有后端舍入差，不能把CPU输出梯度结果当作未保存的GPU cotangent复现。

## 冻结设计与下一步的可区分范围

[E164设计协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_vjp_path_cpu_v1/protocol.json)SHA256为`aec25754d8c7c54bb8cdff189e6b6ba3ce4043fcbaeda7005bfe9c1ac4226609`，绑定11份小输入/证据及7份新增分析源码；当前身份验证通过。17项layout、10项cotangent和7项plan测试分别运行，合计34项全部通过；没有统一重跑34项，不将此合计称为统一端到端测试。当前没有可执行GPU runner，gpu_execution_authorized、accepted、scientific_passed、training_authorized均false，自动启动/重试/延期禁用。

[源码路径审计](../../logs/e163_vjp_path_local_20261011/source_path_audit_v1.json)将目标→输出梯度形成、输出→模型参数VJP、checkpoint重算/图重建和重复变化分开。冻结E163 reference的原序CPU累加可位级重放，全坐标残差区间仍有154943个combined坐标明确超fresh允许差，不能用“最后八项CPU累加”解释全部差异；但没有GPU输出cotangent，也不能确定差异发生在目标梯度入口还是完整模型反向中。exact中间值证书仍只覆盖133682783/156042224坐标，22359441未认证、整数oracle0；全156M误差区间覆盖不等于全156M精确证书。

以下G0/G1均为**未执行、未测成本、不可从本轮设计自动启动的GPU提案**。

| 阶段 | 对照与覆盖 | 调用与资源停止上限 |
|---|---|---|
| G0 | 同后端GPU上只对已保存输出叶点求combined两次+八端点输出cotangent；不加载网络 | 10输出VJP、0参数VJP、0场调用；wall120秒、host RSS2GiB、CUDA allocated1GiB/physical2GiB、export16MiB |
| G1 | 一次完整cold四窗RK4/50图；N1原生combined、N2重复、I1注入G0 combined q、I2注入G0八q原序CPU和；无CFM/Adam分支 | primal800calls+4参数VJP各最多800重算=最多4000calls；wall600秒、host RSS16GiB、CUDA allocated8GiB/physical10GiB、export3GiB |

G1保留前3次图、最后释放，4份全量map各552参数/156042224坐标；float32 raw2496675584字节，加128MiB预留仍在3GiB导出cap内。wall上限包括启动/加载、计算、导出及清理，600秒仅是拟议停止值，不是已证明能完成的成本。目标Linux仍需独立owned-process身份/硬deadline/清理、黏性停止、partial不准入及负控制证明。

原生N1/N2在实际committed Y上的hook必须每VJP恰1次、`float32[1,60,192]`同device/finite、只读并return None；incoming q重复且与G0 combined位级相同。完整N1/N2参数map还须位级稳定，N1/I1须通过原方向/原容差门且报告位级差；任一控制失败阻断进一步归因。N1/I1数值通过仍可能存在入口残差，应与I1/I2受控注入响应同时报告，不能把所有N1/I2阈值差唯一归给q形成。

**I2=`Jᵀ(sum q_i)`不能代替E163 reference=`sum(Jᵀq_i)`。** G1没有新做八个参数VJP，因此不能测/排除下游浮点superposition差异；也没有重复I1/I2、完整非checkpoint或精确梯度控制。通过该方案最多说明新实验中上游反向对受控输出cotangent的数值响应，不能唯一定位GPU operator、复现全部旧154961失败坐标、关闭旧完整0/2任务或升级质量/训练准入。

下一项只在本地实现新的**G0默认校验执行器及负控制准备**：绑定输入/公式/目标后端、计数/资源/停止/partial/身份契约，默认不启动GPU。新的GPU实际执行、目标资源测量和科学结论另行明确，不能由本轮CPU设计通过推导授权。
