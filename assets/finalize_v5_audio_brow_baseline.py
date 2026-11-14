# -*- coding: utf-8 -*-
"""Record E102's fixed baseline probe and negative admission decision."""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1'
RECORD = ROOT / 'paper-workbench/records/2026-09-25-v5-audio-brow-baseline.md'


def read(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    p, s, v, e = (read(n) for n in ('protocol.json', 'summary.json', 'verification.json', 'extraction.json'))
    assert not RECORD.exists() and not (OUT / 'completion.json').exists()
    assert v['status'] == e['status'] == read('visual_review.json')['status'] == 'PASS'
    assert s['status'] == 'SCREEN_REJECTED' and not any(s['utility_gates'].values())
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT / rel) == expected, rel
    assert digest(OUT / 'feature_bank.npz') == e['feature_bank_sha256']
    assert digest(OUT / 'row_source_hashes.json') == e['row_sources_sha256']
    rows = []
    for c in s['clips']:
        if c['split'] == 'check':
            rows.append(f"| {c['clip']} | {c['speaker_constant']['rmse']:.4f} | {c['candidate']['rmse']:.4f} | {100*c['mse_reduction']:+.2f}% | {c['candidate']['within_clip_amplitude_ratio']:.3f} | {c['candidate']['within_clip_correlation']:.3f} |")
    aggregates = []
    for name, title in [('fit', '拟合48片/1152窗'), ('check', '未拟合8片/192窗'), ('known', '旧E100四片/80窗')]:
        m = s['metrics'][name]
        aggregates.append(f"| {title} | {m['speaker_constant']['rmse']:.4f} | {m['candidate']['rmse']:.4f} | {m['mse_reduction_vs_constant']*100:+.2f}% | {m['candidate']['within_clip_amplitude_ratio']:.3f} |")
    check, known = s['metrics']['check'], s['metrics']['known']
    text = f'''# R-2026-09-25-100：音频与说话人预测眉毛基线的固定筛查

用户在E-101后继续授权推进，本轮完成E-102。**固定线性预测器未通过筛查：未参与拟合的8片上，相对说话人常量的MSE仅下降{check['mse_reduction_vs_constant']*100:.2f}%，4/8片改善，片内均值变化幅度只有GT的{check['candidate']['within_clip_amplitude_ratio']*100:.2f}%。三个信息收益门槛与幅度门槛全部失败，不接入主模型。** 主模型没有加载、采样或更新；本轮只在CPU上拟合了一次小型岭回归器，不能写成“完全没有拟合参数”。

## 先冻结片段与模型，再读取拟合标签

数据全来自train缓存`aca2e0b895c84e839f2f08754ceaf7d2`。根据建库日志与对齐manifest重建416片/38468窗的映射；按每个说话人内的`SHA256(E102-audio-brow-v1|clip)`排序，只纳入至少93窗的片段，并排除全部E-100四片。排序前2片为本回归器检查集，随后12片用于拟合：四人共48拟合片/1152窗、8检查片/192窗。每片固定24个等距窗口，索引间隔至少4，即34帧输入之间相隔至少40帧，没有重叠输入。

旧E-100四片80窗只用于额外对照，完全排除在拟合与8片检查之外；这80窗本身相邻重叠，不能宣称独立样本。所有分组、正则强度、截断规则和门槛在拟合前写入协议。这里是**按clip隔离的小回归器开发筛查**；同一说话人的片段可能共享录制背景，原FM也训练过这些train片段，不能当作人物、会话或正式测试集泛化。

输入只含既有128维音频与1024维HuBERT特征，分别在历史20帧、提交10帧和前视4帧取均值，得到3456维；前视范围与原模型相同。说话人ID是唯一非音频输入，不使用表情、动作、情绪/语义标签、GT历史或clip ID作为预测特征。目标为提交10帧的五维物理眉毛均值。

只从1152个拟合窗计算各说话人的音频均值与眉毛均值，并以拟合集音频残差标准差做缩放；特征另除以`sqrt(3456)`。在此基础上解一次`MSE + 0.001·||W||²`岭回归，包含独立的说话人常量截距。没有超参数搜索，也没有用检查片段重新估计归一化、均值或权重。预测预先规定截断到[0,1]，同时保留未截断结果。

## 固定门槛与结果

| 预定检查 | 要求 | 实测 | 判定 |
|---|---|---|---|
| 汇总MSE相对说话人常量改善 | ≥10% | {check['mse_reduction_vs_constant']*100:.2f}% | 失败 |
| 逐片MSE优于常量 | 至少6/8片 | 4/8片 | 失败 |
| 片内去均值MSE相对零变化改善 | ≥10% | {s['check_centered_mse_reduction']*100:.2f}% | 失败 |
| 各检查片均值变化幅度/GT | 每片0.8–1.2 | 0.202–0.671，0/8通过 | 失败 |

这些是本次固定工程筛查，不是感知阈值。均方误差MSE改善6.29%对应RMSE改善3.20%，二者不混称。幅度在每个完整片段的24个窗口均值间计算，不是每帧运动幅度或jerk。

| 数据 | 说话人常量RMSE | 音频预测RMSE | MSE改善 | 片内均值变化幅度/GT |
|---|---:|---:|---:|---:|
{chr(10).join(aggregates)}

拟合片段上MSE改善41.51%，隔离片段仅6.29%，收益没有稳定迁移；片内变化相关性从拟合0.667降至检查0.202。拟合幅度本身也只有GT的38.66%，因此不能把失败简单定性为纯过拟合、纯容量不足或音频完全无信息。它只否决**这组固定特征池化、线性结构和正则设置**作为当前可用的基线替换，不证明所有音频模型都无法预测眉毛。

未截断检查RMSE为{check['raw_candidate']['rmse']:.4f}，幅度为GT的{check['raw_candidate']['within_clip_amplitude_ratio']*100:.2f}%，7.19%的原始预测系数越出[0,1]；截断后RMSE为{check['candidate']['rmse']:.4f}、幅度33.16%。未截断版本同样没有恢复充分变化，不能将失败仅归因于截断。

| 检查片段 | 常量RMSE | 音频RMSE | MSE改善 | 变化幅度/GT | 片内变化相关性 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![逐片可预测性与幅度](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/baseline_predictability.png)

## 为什么旧片段“比原模型误差低”仍不能采用

在已观察过的E-100四片上，原FM的窗口眉毛均值RMSE为{known['archived_FM_mean']['rmse']:.4f}，本预测器为{known['candidate']['rmse']:.4f}，乍看下降22.42%；但**不读音频的说话人常量更低，为{known['speaker_constant']['rmse']:.4f}**。本预测器反而比常量的MSE差9.21%。同时，原FM片内均值变化幅度为GT的103.50%，回归器只有38.59%，常量近乎为零。这个对照说明均值RMSE下降本身不能证明动态表情改善；不是说原FM已经正确，也不是把不同训练量的两个模型作公平排名。

本轮预测的是每窗平均水平，没有输出替换后的完整51维表情曲线。不能由此声称jerk变好、唇形更准、表情更自然，或用逐窗常量拼接冒充无抖动动画。没有将预测器或说话人均值作为生产后处理。

## 决定与下一步

保留全部负结果及权重，停止该候选接入，不在同一8片上调正则、增加模型层数或扩大训练直到门槛通过。E-100的连续目标和E-102的音频基线均未形成合格修复，E-101也没有给出统一的历史放大机制；这些都不等于Flow Matching原理已被否定。

下一项先回到**真实生成眉毛曲线的抖动位置**：复用E-100四条完整滚动链，把每次提交前3个终点与后7个终点分开，核对接缝与段内的速度、加速度和jerk，并与同帧GT、变化幅度、均值误差并列；首窗单列，不把复制前缀或四个前视帧重复计入。这样能区分当前要处理的是均值保真、接缝跳变还是段内高频，而不再根据“均值更接近GT”直接选择减抖方案。该步骤是待执行CPU诊断，不需要新GPU采样；尚未改损失、噪声先验或主模型。

## 复算与边界

实际BeatDataset读取了56个新选片段1344行；E-100四片的首行音频、HuBERT和表情与当前加载器逐值一致，另80行从已绑定快照复用。每行原LMDB记录与HuBERT文件的摘要已保存。特征/目标有限、三组clip交集为空；冻结的特征银行、全部73项源码与输入摘要前后不变。

回归正规方程最大残差{v['normal_equation_max_residual']:.3g}，保存参数重新预测逐值一致，12个检查/旧片段MSE均逐行独立重算。数据提取{e['seconds']:.2f}秒，拟合、评价和图表{v['seconds']:.2f}秒；未初始化CUDA，未加载FM权重，无新FM调用或主模型更新。图表已实际查看并与指标核对。数值验证通过与候选质量失败分别记录。

- [冻结协议、完整片段和索引](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/protocol.json)
- [逐片与汇总结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/summary.json)
- [提取核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/extraction.json) / [数值核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/verification.json)
- [行级数据摘要](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/row_source_hashes.json)
- [固定预测器参数](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/baseline_model.npz) / [全部预测](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/predictions.npz)
- [分析源码](../../assets/probe_v5_audio_brow_baseline.py) / [图表核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/visual_review.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/completion.json)
'''
    RECORD.write_text(text, encoding='utf-8')
    short = '**E-102完成：固定音频眉毛基线未通过**。48片1152窗拟合、隔离8片192窗检查；相对说话人常量MSE仅低6.29%，4/8片改善，变化幅度33.16%GT。一次CPU回归拟合，主模型零更新；下一项定位真实眉毛接缝/段内jerk，尚未执行。'
    for path, link in [(ROOT / 'PROGRESS.md', 'paper-workbench/records/2026-09-25-v5-audio-brow-baseline.md'), (ROOT / 'paper-workbench/tasks.md', 'records/2026-09-25-v5-audio-brow-baseline.md')]:
        old = path.read_text(encoding='utf-8'); assert '> **E-102' not in old
        i = old.index('> **E-101完成')
        path.write_text(old[:i] + '> ' + short + f'见[固定协议、负结果及下一步]({link})。\n\n' + old[i:], encoding='utf-8')
    path = ROOT / 'paper-workbench/tasks.md'; old = path.read_text(encoding='utf-8'); i = old.index('## 已完成') + len('## 已完成')
    path.write_text(old[:i] + '\n\n- [x] E-102完成音频+说话人眉毛基线筛查：1152拟合/192隔离/80旧窗，全部固定门槛失败；参数重放及12片复算通过，不接入主模型。[记录](records/2026-09-25-v5-audio-brow-baseline.md)。' + old[i:], encoding='utf-8')
    path = ROOT / 'paper-workbench/experiments.md'; old = path.read_text(encoding='utf-8'); i = old.index('| E-101 |')
    row = '| E-102 | 音频+说话人眉毛均值可预测性 | 48片1152窗固定岭回归；另8片192窗检查，旧4片80窗对照 | 检查MSE仅优于常量6.29%，4/8片改善，变化幅度33.16%GT；全部门槛失败 | [逐片结果、权重与回执](records/2026-09-25-v5-audio-brow-baseline.md) | 仅固定线性候选筛查，非所有音频模型不可预测性证明或运动修复 | **完成；不接入主模型** |\n'
    path.write_text(old[:i] + row + old[i:], encoding='utf-8')
    path = ROOT / 'paper-workbench/records/README.md'; old = path.read_text(encoding='utf-8'); i = old.index('| R-2026-09-25-099 |')
    row = '| R-2026-09-25-100 | 2026-09-25 | [音频与说话人眉毛基线筛查](2026-09-25-v5-audio-brow-baseline.md) | E-102、E-101、继续授权 | 8片检查MSE仅优于常量6.29%，变化幅度33.16%；固定候选拒绝，CPU拟合一次，主模型零更新 |\n'
    path.write_text(old[:i] + row + old[i:], encoding='utf-8')
    completion = {'status': 'COMPLETE_VERIFIED_CANDIDATE_REJECTED', 'local_time': time.strftime('%Y-%m-%d %H:%M:%S'),
                  'candidate_passed': False, 'verification': 'PASS', 'visual_review': 'PASS', 'baseline_fits': 1,
                  'main_model_updates': 0, 'new_FM_network_calls': 0, 'cuda_initialized': False, 'default_changed': False,
                  'source_count': 73, 'summary_sha256': digest(OUT / 'summary.json'), 'model_sha256': digest(OUT / 'baseline_model.npz'),
                  'predictions_sha256': digest(OUT / 'predictions.npz'), 'record_sha256': digest(RECORD), 'record': str(RECORD)}
    write('completion.json', completion)
    write('status.json', {'stage': completion['status'], 'candidate_passed': False, 'main_model_updates': 0, 'completion': 'completion.json'})
    print(json.dumps(completion, ensure_ascii=False))


if __name__ == '__main__':
    main()
