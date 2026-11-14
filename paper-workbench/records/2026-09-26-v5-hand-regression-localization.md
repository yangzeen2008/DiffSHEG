# E-139：E-138首窗、手指与右腕退化定位

状态：归档输出只读诊断完成；零新模型窗、零优化器更新。五条已见验证开发片、四位说话人、一个随机流；不是独立确认。

## 结果与解释边界

绑定E-138保存数组、原始数据和全部生产源码哈希，按SO(3)逐关节误差复算。四组全局手臂／手指RMS与既有汇总一致。每窗只统计真正提交的20:30十帧；各窗口原有历史不混入姿态评分。

[独立四元数复算](../../assets/verify_v5_gesture_regression.py)另核对1016个全局／逐窗／逐关节／分期姿态标量，与矩阵相对旋转实现一致；[核验回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_regression_v1/verification.json)绑定报告和脚本哈希。

| 手指姿态RMS，° | E9真实历史 | E138真实历史 | E9自身历史 | E138自身历史 |
|---|---:|---:|---:|---:|
| 全20窗 | 8.4534 | 8.3966 | 13.5795 | 14.7422 |
| 首窗 | 13.0874 | 16.4104 | 13.0874 | 16.4104 |
| 后续早4窗 | 9.303 | 8.867 | 16.365 | 17.134 |
| 中间5窗 | 7.716 | 7.102 | 12.974 | 14.969 |
| 后10窗 | 7.836 | 7.577 | 12.665 | 13.352 |

自身历史手指平方误差增加32.9296 deg²，其中每窗残差均值项增加29.2979 deg²（88.97%），去均值项增加3.6317 deg²（11.03%）。这里严格分解的是各局部关节坐标下`log(R_GT^T R_pred)`的均值与时间变动，方差恒等式逐组核验；**不是可独立修复的因果份额，也不证明直接减均值能恢复动作**。

首窗直接贡献全部新增平方误差的14.88%，剩余85.12%发生在后续提交区。这不等于首窗只造成14.88%影响，因为后续历史传播未被因果隔离。两模型均只有3/5片的后段误差大于早段，不能继续概括成“越滚越漂”。片2000首窗反而改善11.03°→7.60°，随后自身历史误差仍明显增加，支持不能只改首窗的判断。

滚动手指退化较集中的关节是左右无名指／小指／中指近端，逐关节及全部逐窗结果均保存，未据此事后挑选少数好关节。片4000的右腕段内jerk RMS为5.7177→8.3576，GT为3.2172；右上臂和右前臂反而降低，左腕为3.2627→4.1732，GT为4.7290。因此不能把该片手臂整体jerk+15.02%全部归为上臂的问题，也不能称两侧手腕都过强。

## 可观看证据

按已公布的三个滚动手指姿态失败片0/2000/4000全部出片，未按画面好坏选择。原速15fps、每片200帧13.33秒、同源音频；上排全身、下排固定腕部坐标的双手近景。根和下半身固定；手部局部坐标仅用于看清手指，不作为修复输出。原BVH到缓存旋转最大误差三片均小于0.000011°，三个视频完整解码通过。

- [全部五片时间曲线](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_regression_v1/finger_timelines.png)
- [片0原速手部对照](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_regression_v1/clip0_hands.mp4)
- [片2000原速手部对照](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_regression_v1/clip2000_hands.mp4)
- [片4000原速手部对照](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_regression_v1/clip4000_hands.mp4)
- [逐窗、逐关节机读结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_regression_v1/summary.json)／[视频来源核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/gesture_regression_v1/visual_metadata.json)

已检查时间曲线与代表帧；例如片2000第4秒可见E138手指屈伸形态与GT偏离。骨架投影没有表面接触／面部网格，未做独立盲评，不能据此宣布动作不合法或自然度已定。首次渲染使用缓存简称RHand而原BVH名为RightHand，发生于生成视频之前；修正名称后重新执行，旧错误日志保留。

## 下一项的单一假设

采用[E-140训练时手腕／手指场保持](2026-09-26-v5-hand-field-preservation.md)：从原E9重开同预算分支，用冻结E9在相同FM输入上的手部预测约束续训漂移，保留E138表情隔离，不再追加E138。该候选同时作用于现有无历史／真实历史训练行，不伪造生成历史后的GT衔接目标；是否能守住自身历史质量交给完整ODE终点评估，不能由本诊断直接放行。
