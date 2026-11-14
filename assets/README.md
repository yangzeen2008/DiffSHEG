# 工具与可视化资源索引

本目录包含既有命令入口和相互导入的脚本，暂不批量搬迁，以免破坏服务器上传、历史命令及资源相对路径。
新增回归检查放入 `../tests/regression/`；实验报告放入 `../paper-workbench/records/`，不要继续混入本目录。

| 类型 | 文件名/目录 | 用途 |
|---|---|---|
| E-146提交序列与历史门槛 | `v5_committed_sequence_audit.py`、`audit_v5_hand_residual_sequence.py`、`verify_v5_hand_residual_sequence.py` | 真实20+10+4提交时间轴；E145各60/60历史交接不一致，拼接边界jerk+43.92%/+62.07%；7项回归及21面板核验通过，零新采样/训练；工作台R-036 |
| E-145离线手指残差目标 | `screen_v5_hand_residual_target.py`、`verify_v5_hand_residual_target.py` | 单一冻结候选、CPU4.83秒，GT目标姿态改善但6/302项局部活动门槛失败；矩阵/四元数独立核验，零新推理/训练，停止拟合；工作台R-035 |
| E-144手指历史输入诊断 | `reserve_v5_hand_history_distribution.py`、`probe_v5_hand_history_distribution.py`、`analyze_v5_hand_history_distribution.py` | 元数据排除134源片，四条新诊断train片两模型128滚动窗+10重放；均值/动态误差、训练噪声尺度及离线硬接GT检查，3562标量复核；四保留片不读，工作台R-034 |
| E-143分组历史诊断 | `probe_v5_hand_history_groups.py`、`analyze_v5_hand_history_groups.py` | 本地两模型×手指/其余关节历史四格，210窗/510.30秒、2020标量复核；模型零更新、没有服务器操作；工作台R-033 |
| E-141/142残余手部诊断 | `analyze_v5_hand_field_regression.py`、`verify_v5_hand_field_regression.py`、`render_v5_hand_field_regression.py`、`probe_v5_hand_history_factorial.py`、`analyze_v5_hand_history_factorial.py` | 已存输出定位及模型×历史四格诊断；3254+200独立标量核验、50窗精确回放，零训练更新；工作台R-031/032 |
| E-140远程有界试训 | `run_v5_hand_field_preservation_remote_v1.py`、`analyze_v5_hand_field_preservation_remote_v1.py` | 48GB服务器完成5轮与同服务器E9双历史评价，独立核验通过、4项质量门槛失败；检查点已回传，不自动扩轮，见工作台R-2026-09-26-030 |
| E-139只读手部定位 | `analyze_v5_gesture_regression.py`、`verify_v5_gesture_regression.py`、`render_v5_gesture_regression.py` | E138首窗／逐关节／时间定位、1016标量独立复算及三个失败片原速手部视频；工作台R-2026-09-26-028 |
| E-140资源停止 | `run_v5_hand_field_preservation_v5.py`、`finalize_v5_hand_field_resource_stop.py` | 手部场保持单步通过但第218个微批次OOM；5轮未完成、无终点。v1–v5保留执行证据，不自动重跑；工作台R-2026-09-26-029 |
| E-138已完成有界消融 | `run_v5_late_gesture_isolation_v3.py`、`analyze_v5_late_gesture_isolation_v3.py` | 项目`.venv`固定Torch2.1.0；E9全数据手势隔离5轮已完成并未过质量门槛，不自动再跑或扩轮。v1/v2保留失败证据，当前结论见工作台R-2026-09-26-027 |
| 服务器编排 | `server_*.py` | 同步、训练、pilot、最终验证；执行前确认目标服务器与参数 |
| 数据与旋转审计 | `audit_*.py`、`analyze_*.py` | 缓存、对齐、前缀和旋转问题分析 |
| 本地有界验证 | `download_local_v5_probe_data.py`、`probe_local_v5_gradients.py`、`smoke_local_v5_training.py` | 只读下载 24 窗口、完整模型只读梯度探测、全新模型严格三步更新；不是正式训练入口，拒绝覆盖已有结果 |
| 本地配对诊断 | `probe_local_prefix_modalities.py`、`probe_local_temporal_candidates.py` | 固定历史/同随机流的模态前缀介入与分组梯度候选；无训练更新，不改变默认值 |
| 本地配对短训 | `train_local_v5_paired_short.py` | 基线/A 同初始化、严格各 64 步及纯输出对照；仅 16 个训练窗口，不是正式 pilot，不保存临时模型权重 |
| 本地完整数据准入 | `download_local_training_cache.py`、`benchmark_local_v5_batches.py`、`local_v5_pilot.py`、`local_v5_pipeline.py` | 校验下载、显存容量测试、完整数据预检/smoke/五轮试训；失败即停，不自动恢复或扩大训练 |
| 对比统计 | `compare_*.py`、`plot_*.py` | 汇总候选设置与连续性证据 |
| 视觉材料准备 | `prepare_*.py`、`select_*.py`、`create_boundary_blind_review.py` | 选片、整理输入、盲评材料 |
| 渲染与编码 | `render_*.py`、`encode_lookahead_review.py`、`merge_audio.py` | Blender 和视频输出 |
| 下载与导出 | `download_*.py`、`sync_v1_bvh_export.py` | 保留断点下载和 BVH 导出入口 |
| 人脸资源 | `face_models/`、`inspect_rocketbox_face_rig.py` | Rocketbox 模型及绑定检查 |
| 原始资源 | `beat_visualize.blend`、`beat_visualize.blend1`、`data.tar.gz` | 原场景、备份及数据包，不视为可删缓存 |
| 环境 | `environment.yml`、`requirements.txt` | 依赖记录 |

脚本存在不表示当前实验应执行它。当前计划以 [任务看板](../paper-workbench/tasks.md) 为准。
