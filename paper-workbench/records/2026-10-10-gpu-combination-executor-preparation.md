# E161：真实GPU零更新组合检查的执行准备

记录：R-2026-10-10-004；实验E-161；决策D-109。承接[E160 CPU组合等价](2026-10-10-rollout-gradient-combination-preparation.md)。本轮按用户要求补齐执行器、资源停止和梯度复核协议；交付状态为 **PREPARED_NOT_RUN**，尚未执行真实GPU检查或研究模型训练。

## 执行器与状态生命周期

新增[CLI执行器](../../assets/run_v5_rollout_combination.py)、[组合运行内核](../../utils/rollout_combination_gpu_runtime.py)、[新包准备器](../../assets/prepare_v5_rollout_combination.py)及[模型外验收器](../../assets/verify_v5_rollout_combination.py)。默认命令仅验证；只有显式`--execute`进入受监督进程。内部worker拒绝无所属监督器的调用，已有输出目录和冻结包不覆盖。

实际执行只允许绑定的E9研究基线、完整Adam1510步、epoch10及batch4原损失，552项参数严格加载。先在train模式消费`original_total`的参数VJP，记录B1并释放图，然后恢复B0；在eval模式执行完整RK4/50四活动窗，将八个物理终点各乘1/8，执行一次加权参数VJP，再合并两分支梯度。不赋值`.grad`、裁剪、执行Adam或保存候选权重。1/8是工程系数，正式训练lambda与稀疏频率未选择。

缓冲、混合模块模式和随机状态由隔离上下文恢复；模型、完整Adam及执行状态做前后哈希比较。真实大模型不做参数/Adam全量deepcopy；若参数或Adam变更，拒绝并退出进程，不宣称已恢复被修改的全部状态。

## 梯度参考与成本范围

每例从相同B0及RNG重新生成八个终点独立VJP，在线CPU累加成参考；不使用E158未保存的原始向量或历史摘要作为逐参数参考。保存combined/reference的original、weighted-rollout和total六组向量，分块float32 NPY与明确参数索引，禁用pickle。模型外验收逐坐标复算两条路径的total及三组差异；None、连接全零、shape、dtype、非有限值和全部参数覆盖均须保持。

float32预注册数值门为`rtol=1e-4, atol=1e-6`，normal/checkpoint输出门为`atol=1e-5`；paired输出、入口历史与B1要求逐位相同。数值门仅为工程复核，不是质量门，失败不放宽阈值。

| 案例 | 普通前向 | 组合checkpoint前向与VJP | 新八分量参照前向与VJP | 总RK4场调用 |
|---|---:|---:|---:|---:|
| Scott / 144123 / cold | 800 | 1600 | 7200 | 9600 |
| Scott / 144123 / self | 1000 | 1800 | 7400 | 10200 |

每条路径另有一次CFM batch4前向和一次原损失VJP，共每例两次，计入墙钟但在RK4场计数之外。组合两分支耗时、普通parity、新参考、保存/复核和总成本分开记录。调用数已由完整CPU合成图核对，真实GPU计数及吞吐仍待实测；不增加历史八例的独立覆盖。

## 资源停止与终态

[父进程监督器](../../utils/rollout_process_supervisor.py)使用Windows Job或Linux独立进程组及`/proc`，治理所属进程与已观察后代。固定每例1800秒、全程3600秒、串行两例；主机进程树RSS32GiB、CUDA allocator32GiB、CPU梯度8GiB，启动空闲显存至少34GiB。

广泛源码与checkpoint哈希在已受监督worker中执行；父仅读取有界普通协议文件。GPU执行、保存后逐坐标复核、独立CPU验收进程共用初始aggregate deadline；最后回执写完仍重查，超时不得保留accepted=True。停止后只有固定的进程清理宽限，不延长有效执行预算。

心跳由独立线程原子写入，绑定所属进程PID、nonce、顺序、时间戳及固定案例顺序；缺失、过期、畸形、越界或完成凭证不全均停止。Windows虚拟环境redirector和实际worker双PID分别记录，实际worker须先经Job成员验证。心跳文件原子替换的Windows单次I/O重试窗口固定100ms，持续占用仍失败；不重跑模型案例或重置时限。

墙钟由父独立强制，RSS为父轮询门；CUDA为allocator限制加worker遥测/协作检查，不冒称操作系统硬物理显存隔离。成功须worker、独立复核和所属进程清理全部通过。Linux现场进程组/逃逸后代清理需在目标主机做CPU预检，本机Windows测试不能替代它。

## 当前证据与冻结交付

- [相关CPU完整日志](../../logs/rollout_combination_preparation_20261010/cpu_checks.log)及[精确回执](../../logs/rollout_combination_preparation_20261010/cpu_checks_receipt.json)：87项、86通过/1 Linux现场跳过；unittest51.258秒，含导入55.266秒，CUDA未初始化。这不是新的全仓436项运行。
- [Windows监督器开发与最终摘要](../../logs/rollout_process_supervisor_20261010/supervisor_cpu_summary_v1.json)：保留最初双PID和共享句柄失败及修复日志。
- [冻结新协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/rollout_combination_v1/protocol.json)：重新绑定当前E159/E160/E161源码；旧68-source冻结包仅作输入provenance，不复用其运行准入。
- [准备与默认验证回执](../../logs/rollout_combination_preparation_20261010/preparation_receipt.json)：不反序列化研究checkpoint，不初始化CUDA，未连接服务器。
- [当前源码与最小材料包清单](../../logs/rollout_combination_preparation_20261010/bundle_manifest.json)：哈希绑定、无模型权重或完整训练数据；旧包与用户工作区保留。

质量仍`NOT_EVALUATED`，训练仍未准入。下一步先完成目标Linux主机的CPU监督器预检，再按唯一冻结协议执行零更新GPU检查；不得根据本轮CPU通过选择科学lambda、自动单步更新或启动pilot。

协议SHA256：`ca716ee4ad7b847f6f404b0b936559ae3a71930ca41b4383483c7f4c2ab12da2`，当前运行依赖86份。日后任一绑定源码变化均须另建新版本，不能改旧协议sidecar使旧名义检查继续。

默认验证入口（本轮已运行，不加载研究权重）：

```powershell
.\.venv\Scripts\python.exe assets\run_v5_rollout_combination.py --protocol bvh_output\root_motion_validation\principal_v5_temporalA\rollout_combination_v1\protocol.json
```

目标主机CPU预检用`python -m unittest tests.regression.rollout_process_supervisor_checks -v`。后续GPU入口在同一命令添加`--execute --expected-protocol-sha256 ca716ee4ad7b847f6f404b0b936559ae3a71930ca41b4383483c7f4c2ab12da2`，使用新的`--out`目录；本轮没有运行该入口。离线复核入口为`assets/verify_v5_rollout_combination.py --protocol <冻结协议> --output <已完成run>`；PASS仍需最终`acceptance_receipt.json`及GPU/独立CPU监督回执均完成且预算内，不能仅凭raw坐标通过。
