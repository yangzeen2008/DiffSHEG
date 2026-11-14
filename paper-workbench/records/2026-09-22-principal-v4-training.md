# 2026-09-22 主值轴角 v4 训练启动

用户确认服务器已启动，要求开始训练。遵循此前准入门槛：新缓存 → 生产规模 smoke → 五轮 pilot → 同口径纯输出验证；不直接进行 20/500 epochs。

## 实例与保护

- SSH：`connect.westd.seetacloud.com:42573`；已验证 SSH 握手和认证。
- 首次快照：`autodl-container-jb0h2d8heu-b25f1601`，GPU 报告 RTX 4090 / 49140 MiB，空闲；数据盘可用约 293 GiB。
- 项目：`/root/DiffSHEG` 指向 `/root/autodl-tmp/DiffSHEG`。
- 现存 sync-v1/v2 缓存和旧模型保留，不覆盖、不续训、不改标签。
- 同步前备份：`.codex_backups/20260921T172706Z_root_motion_sync`，已回读校验同步文件的哈希。
- 凭据只用于当前连接的内存，不写入代码、文档或日志。

## 冻结范围

| 项目 | 设定 |
|---|---|
| 数据集目录 | `beat_4english_15_141_sync_v3_principal_v4` |
| smoke 实验 | `beat_FM_aa_principal_v4_lookahead4_smoke_v1` |
| pilot 实验 | `beat_FM_aa_principal_v4_lookahead4_pilot_v1` |
| 缓存 / 训练逻辑 | motion v4 / logic v4 |
| 时序 | 34 帧，20 已知 + 10 提交 + 4 前视，15 FPS |
| pilot | 5 epochs，batch 256，累积 1，lr 0.0002，seed 1234 |
| 验证 | 每轮；最多 512 样本；固定验证 seed 1234 |
| 后处理 | release blend / 限速 / 平滑均为 0 |
| 模型参数 | 复用上一 lookahead4 pilot 的损失与架构设定；更换已修复的代码和目标规范，不加载旧权重 |

## 有界执行器

[server_principal_training.py](../../assets/server_principal_training.py) 是一次性本地协调进程，不是新建的定时任务。

流程：拒绝并发项目任务及覆盖 → 备份同步 → 服务器回归检查 → 本地 HuBERT 权重检查 → 新目录预处理/统计/LMDB/HuBERT → 完整源数据对齐审计 → manifest/统计绑定检查及全部 LMDB/HuBERT 有限值检查 → smoke → smoke checkpoint 有限值/配置核验 → 启动五轮 pilot。

任一步失败则停止后续推进；不自动换参重试、不删除缓存、不恢复旧 checkpoint、不关闭服务器。准备最多等 6 小时，smoke 最多等 30 分钟；超时只停止协调，不杀远程进程。

准备阶段的本地协调进程需保持本机运行和网络连接。该进程已于 01:39:04 成功结束，五轮试训也已完成，不再依赖本地协调进程。不得再次直接执行 `run` 覆盖本次实验。

```powershell
# 查询（安全只读；交互输入密码）
.\.venv\Scripts\python.exe assets/server_principal_training.py status --port 42573
```

远程缓存日志：`logs/build_beat_4english_15_141_sync_v3_principal_v4.log`。
远程训练日志：`logs/train_beat_FM_aa_principal_v4_lookahead4_pilot_v1.log`。

## 当前证据

- 本地 77 项回归通过。
- 服务器运行 77 项：76 通过、1 跳过（原始 BVH/JSON/WAV 三件套不齐；该项本地已通过）。这不替代后续服务器全量对齐与缓存审计。
- 服务器 HuBERT 本地权重可加载，CUDA 可用，PyTorch 2.1.0+cu121。
- 01:27:30（北京时间）缓存流水线开始，远程 PID 1983；01:28:16 回读仍正常运行，训练集已生成 125/416 段，尚未开始参数训练，GPU 暂空闲符合 CPU 预处理阶段。
- 一次性协调器 session 17048 已完成并退出；01:37:14 新缓存完成，完整源数据/载荷与绑定审计及 smoke 通过后启动五轮 pilot。
- 01:45:48 五轮完成（最后 Epoch 4），约 7 分钟；最后常规验证 MSE 0.0436271 / PCK 0.9631067；无前缀首窗验证 MSE 0.1153108 / PCK 0.8804756（64 样本）。两种指标口径不能混用。
- 01:49 后回读无训练进程、GPU 空闲；`latest.tar` 配置/统计量/缓存身份/全部张量有限值核验通过，`mse_best.tar`、`pck_best.tar`、`ckpt_e004.tar` 均存在。
- 新协调器的命名隔离、1/5 轮预算、20+10+4 条件、禁止续训以及新缓存名称传递已做独立检查。
- 服务器代码同步完成；后续阶段以实时日志/进程为准，不将队列已启动等同于参数训练已开始。

五轮完成后仍须 checkpoint 核验、100 窗口纯输出与视听评审；这份启动记录不证明质量已改善，也不放行长训练。
