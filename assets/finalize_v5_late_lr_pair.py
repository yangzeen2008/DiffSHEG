# -*- coding: utf-8 -*-
"""Document verified E095 outputs; no training or sampling."""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
RECORD = ROOT / 'paper-workbench/records/2026-09-25-v5-late-lr-intervention.md'


def read(name):
    return json.loads((OUT / name).read_text(encoding='utf-8-sig'))


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    summary, report, verification = read('summary.json'), read('report.json'), read('verification.json')
    assert verification['status'] == 'PASS'
    assert read('visual_review.json')['status'] == 'PASS'
    assert read('visual_metadata.json')['full_decode'] == 'PASS'
    protocol = read('protocol.json')
    for relative, expected in protocol['source_hashes'].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    drift = read('drift_description.json')
    assert hashlib.sha256((ROOT / drift['source_file']).read_bytes()).hexdigest() == drift['source_sha256']
    regions = read('face_region_description.json')
    for label in ('e9', 'control', 'low_lr'):
        assert regions['outputs'][label] == report['evaluation'][label]['outputs']
    def val(label, mode, key):
        return summary['models'][label][mode]['global'][key]
    columns = [(label, mode) for mode in ('teacher', 'rolling') for label in ('e9', 'control', 'low_lr')]
    rows = []
    for key, name, digits in (
        ('arm_jerk_ratio', '手臂段内jerk/GT', 3), ('arm_pose_rms_deg', '手臂姿态RMS/°', 3),
        ('finger_pose_rms_deg', '手指姿态RMS/°', 3), ('finger_jerk_ratio', '手指段内jerk/GT', 3),
        ('arm_speed_ratio', '手臂速度/GT', 3), ('arm_excursion_ratio', '窗口手臂幅度/GT', 3),
        ('boundary_arm_jerk_ratio', '条件边界手臂jerk/GT', 3), ('stitched_arm_jerk_ratio', '完整提交链手臂jerk/GT', 3),
        ('face_rmse', '全脸系数RMSE', 5), ('mouth_jaw_rmse', '嘴/颌系数RMSE', 5), ('jaw_open_rmse', 'jawOpen RMSE', 5)):
        rows.append('| ' + name + ' | ' + ' | '.join(f'{val(a,b,key):.{digits}f}' for a,b in columns) + ' |')
    chain_rows = []
    for t, r in zip(summary['paired_low_lr_vs_control']['teacher']['chains'], summary['paired_low_lr_vs_control']['rolling']['chains']):
        chain_rows.append(f"| {t['start']} | {t['arm_jerk_change_percent']:+.2f}% | {r['arm_jerk_change_percent']:+.2f}% | {r['pose_error_change_percent']:+.2f}% | {r['face_error_change_percent']:+.2f}% |")
    initial = RECORD.read_text(encoding='utf-8')
    old = '用户在E-094结果后要求“好继续推进”，本轮执行E-095。**两组各5轮训练完成，均已保存E14/Adam2265终点；正在做零更新连续输出评估，尚无终点质量结论。**'
    new = '用户在E-094结果后要求“好继续推进”，本轮完成E-095。**E9之后降LR相对同预算维持LR，自身历史手臂jerk低16.85%、姿态误差低10.24%，幅度93.0%接近GT；但全脸系数RMSE高11.21%，并非双模态全面胜出。相对E9起点，jerk仅下降0.57%，主要收益是幅度由80.6%恢复至93.0%及手臂姿态略改善。**'
    assert old in initial and '## 完整终点结果' not in initial
    initial = initial.replace(old, new, 1).replace('本轮尚未产生终点质量结论，不修改默认推理或正式发布模型，不扩到20/500轮。', '两份终点均隔离保存，未修改默认推理或正式发布模型，未扩到20/500轮。')
    section = f'''

## 完整终点结果

以下为三份模型×双历史×原100窗的全局等支持RMS，不是逐链比例的均值。每种条件共1000提交帧，段内只计每窗20–29帧；条件边界排除无条件首窗。jerk与速度在同15FPS下比较比值；窗口幅度是相对该窗口首提交帧的旋转偏移，不能替代整段运动范围。

| 指标 | E9真实历史 | 原LR真实历史 | 低LR真实历史 | E9自身历史 | 原LR自身历史 | 低LR自身历史 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

低LR相对同E9起点、同新增训练量的原LR对照，自身历史手臂段内jerk下降16.85%、条件边界jerk下降14.68%、整条提交链jerk下降15.73%、姿态RMS下降10.24%、手指jerk下降13.29%。速度从113.7%回到98.8%GT，窗口幅度从105.0%变为93.0%GT。两种历史的手臂段内jerk均在全部五条链更低，自身历史手臂姿态也在全部五条链更好。

但低LR全脸系数RMSE真实历史/自身历史分别比对照高3.80%/11.21%，自身历史五条链全部更差；真实历史条件边界手臂jerk反而高4.13%。因此不能按手势指标单独晋升联合模型，不能称为整体质量胜出。

还必须区分相对对照与相对起点：低LR自身历史jerk从E9的1.414到1.406，仅下降0.57%；窗口幅度从80.6%到93.0%，增加12.4个百分点；手臂姿态从31.59°到29.91°，下降5.30%。但手指姿态从13.58°到14.87°、全脸RMSE从0.12608到0.13028、全关节旋转MSE上升3.25%。维持LR继续训练的jerk则比起点高19.58%，姿态误差高5.50%，而表情误差低7.09%。继续训练并不保证各指标单调改善。

![E9之后降LR配对结果](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/full_cache_lr_comparison.png)

## 全部逐链差异

下表为低LR相对原LR的变化，负数表示该误差或jerk更低。链3000的自身历史全脸误差增加27.31%，不是仅有一个均值上的小幅取舍。

| 起点 | 真实历史手臂jerk | 自身历史手臂jerk | 自身历史手臂姿态RMS | 自身历史全脸RMSE |
|---|---:|---:|---:|---:|
{chr(10).join(chain_rows)}

## 幅度背景与补充定位

预先列入的描述项`jerk_ratio/speed_ratio`，E9/原LR/低LR自身历史分别为1.6033/1.4873/1.4237。低LR相对对照低4.28%，小于原始jerk的16.85%降幅；真实历史两终点分别1.4409/1.4509，基本接近。因此原始jerk需与速度、幅度共同解释，不能把全部下降都视为抑制额外高频的证据；该比值也不能证明只发生等比例缩放或感知质量相同。

以下两项是看到对照结果后增加的**事后描述**，仅使用已保存数组，没有新增训练、采样或质量门槛：

- **时间分布**：全部20窗和五条链均保留。低LR自身历史手臂姿态前5窗/后5窗为31.16°/32.63°，对照为36.04°/35.36°；低LR首窗（无条件）已约29.3°。曲线明显非单调，不支持仅凭全局差距便写成“越滚越漂”。低LR真实历史整体18.91°，自身历史29.91°，说明自身历史条件下偏差仍更大，但初始化、多解性与历史传播的因果贡献尚未拆开。
- **表情分区**：沿用既有22–48索引的27个嘴/颌系数，与其余24个系数作平方误差分解。低LR自身历史嘴/颌RMSE仅比对照高0.65%，其余24维RMSE由0.14712到0.16869，高14.66%；后者贡献了全脸净MSE增量的98.59%。真实历史嘴/颌略改善，其余24维却更差。保留全部51维MSE，不据此猜测具体动作单元，不把系数RMSE等同面部观感或音唇同步。

![连续生成的误差时间分布](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/drift_description.png)

## 执行与核验

主运行{report['elapsed_seconds']:.2f}秒（约41分33秒）；原LR/低LR训练分别{report['endpoints']['control']['training_seconds']:.2f}/{report['endpoints']['low_lr']['training_seconds']:.2f}秒，双历史评估分别{report['evaluation']['control']['seconds']:.2f}/{report['evaluation']['low_lr']['seconds']:.2f}秒。峰值CUDA分配{report['peak_allocated_mib']:.2f}MiB，全部在冻结预算内；没有运行STOP、重启、缩批、Adam重置或预算扩展。

独立CPU核验通过：两组各1505条微批次记录、755次新增更新、192,340次样本访问；每轮完整38,468窗口与尾批权重、相同排列/随机流、完整Adam2265步、模型与优化器保存hash、实际LR及数值配置、62项源码和缓存绑定均一致。恢复smoke与两组真实首步的损失/梯度逐值相同。首轮到末轮平均训练损失原LR297.679→278.953，低LR276.322→263.253；这是训练目标拟合的描述，不代替输出评价。

15份更新前基线输出精确重放通过；本轮GT/音频/归一化数据与E-094逐值一致。新增400份终点窗口、复用200份E9基线，共600份数组/30个链-条件-模型案例复算通过；重放15份另计。每个有条件窗口前缀准确，首窗真实历史/自身历史逐值相同。原100窗仍是已知开发回归，不是独立确认；没有读取R-016/017/052预留候选链。

[同音频四栏视频](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/val_chain0_comparison.mp4)为固定预选链0的200提交帧/15FPS，依次GT、E9、原LR、低LR，三个模型均自身历史。GT相对源BVH最大旋转误差0.0000103°，完整视频解码及0/5/10秒代表帧检查通过。图表/误差曲线标签清晰无裁切。固定根与下半身、无脸模、无平滑/限速；这验证诊断呈现，不是盲评或自然度认证。

## 判断与后续方向

本轮说明在共同E9起点下，降低LR能改善相对对照的手势抖动/姿态/幅度取舍；不能把E-094早阶段的结果直接推广到这个阶段，也不能据本轮宣称晚降优于早降，因为缺少早降分支继续到E14的同总预算对照。它没有证明最优时机、充分收敛或底层原理正确/错误。

目前更具体的问题是：**手势收益与面部非嘴颌系数退步并存，自身历史姿态仍偏离GT约30°**。没有理由仅凭一个jerk数字增加长训，或用后处理掩盖这一取舍。下一项优先做零更新定位：核对当前51维表情顺序，将保存的每维误差映射到实际动作单元；区分均值偏置、变化幅度与真实历史/自身历史差异，再决定是否值得设计分模态优化或历史条件消融。此提议尚未执行，不自动混接两份模型、不改默认、不启动更多训练。

## 完整产物

- [运行报告与终点身份](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/report.json)
- [全局/逐链指标与幅度背景](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/summary.json)
- [独立CPU核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/verification.json)
- [时间分布与全部逐窗误差](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/drift_description.json) / [重算脚本](../../assets/describe_v5_late_lr_drift.py)
- [表情分区及全部51维MSE](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/face_region_description.json)
- [视觉源核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/visual_metadata.json) / [视觉检查回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1/visual_review.json)
- [维持LR E14](../../checkpoints/beat/beat_FM_aa_principal_v5_late_lr_control_v1/model/ckpt_e014.tar) / [降低LR E14](../../checkpoints/beat/beat_FM_aa_principal_v5_late_lr_low_lr_v1/model/ckpt_e014.tar)
'''
    RECORD.write_text(initial + section, encoding='utf-8')
    short = '**E-095完成：E9之后降LR改善手势，表情仍有代价**。同E9/完整Adam、两组各5轮至E14；低LR相对对照自身历史手臂jerk低16.85%、姿态误差低10.24%，幅度93.0%GT，但全脸RMSE高11.21%。相对E9，jerk仅下降0.57%，主要恢复幅度，姿态仍29.91°。41分33秒完成，600窗/30组核验与图/视频检查通过；不改默认。下一步优先零更新定位非嘴颌表情误差，未启动更多训练。'
    for path, link in ((ROOT/'PROGRESS.md', 'paper-workbench/records/2026-09-25-v5-late-lr-intervention.md'), (ROOT/'paper-workbench/tasks.md', 'records/2026-09-25-v5-late-lr-intervention.md')):
        lines = path.read_text(encoding='utf-8').splitlines()
        matches = [i for i, line in enumerate(lines) if line.startswith('> **E-095评估中')]
        assert len(matches) == 1
        lines[matches[0]] = '> ' + short + f'见[完整结果]({link})。'
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    path = ROOT/'paper-workbench/experiments.md'
    lines = path.read_text(encoding='utf-8').splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith('| E-095 |'))
    lines[index] = '| E-095 | v5在E9之后降LR | 同E9/Adam1510；维持2e-4与降至2e-5各5轮至E14/2265；原100窗/双历史 | 低LR自身历史jerk1.406对1.691、姿态29.91°对33.33°、幅度93.0%对105.0%；全脸RMSE却高11.21%；41分33秒/600窗核验通过 | [完整指标、图和视频](records/2026-09-25-v5-late-lr-intervention.md) | 已知回归；无同总预算早降/晚降排名、独立确认或整体质量认证 | **完成；手势收益与表情退步并存，不改默认** |'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    path = ROOT/'paper-workbench/tasks.md'
    text = path.read_text(encoding='utf-8')
    index = text.index('- [x] E-094正式全数据')
    text = text[:index] + '- [x] E-095同E9完整Adam的晚阶段LR配对完成：两组各5轮/755更新，600窗与30组复算通过；低LR手臂jerk和姿态更好，全脸更差，已保存全部逐链、误差曲线与视频，不改默认。[结果](records/2026-09-25-v5-late-lr-intervention.md)。\n' + text[index:]
    path.write_text(text, encoding='utf-8')
    write('completion.json', {'status': 'COMPLETE_VERIFIED_NOT_PRODUCTION', 'local_time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'main_run_seconds': report['elapsed_seconds'], 'source_count': len(protocol['source_hashes']),
        'extra_training_or_sampling_after_main_run': False, 'verification': 'PASS', 'visual_qa': 'PASS',
        'conclusion': 'Lower LR at common E9 improves gesture tradeoffs relative to matched control, but worsens facial fidelity. Jerk barely changes from E9 while excursion recovers. No promotion.',
        'post_hoc_cpu_descriptions': ['drift_description.json', 'face_region_description.json'], 'record': str(RECORD)})
    write('status.json', {'stage': 'COMPLETE_VERIFIED_NOT_PRODUCTION', 'main_run_seconds': report['elapsed_seconds'],
        'verification': 'PASS', 'visual_qa': 'PASS', 'active_training_or_sampling': False})
    print(str(RECORD))


if __name__ == '__main__':
    main()
