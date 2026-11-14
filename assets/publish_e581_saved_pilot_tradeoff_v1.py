"""Publish the completed saved-output audit and its concrete stop decision."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import audit_e581_saved_pilot_tradeoff_v1 as a

SELF = 'assets/publish_e581_saved_pilot_tradeoff_v1.py'


def main():
    result_path = a.NS + '/descriptive_tradeoff_v1.json'
    r = a.read(result_path)
    for b in r['case_bindings'] + r['source_bindings'] + [r['score_binding'], r['input_handoff_binding']]:
        a.check(b)
    a.require(r['status'] == 'PASS_E581_EXISTING_OUTPUT_DESCRIPTIVE_ACCOUNTING' and r['case_count'] == 64, 'Completed existing-output audit')
    pose_delta = r['pose_MSE']['delta_x0_minus_velocity']
    face_delta = r['face_MSE']['delta_x0_minus_velocity']

    def number(x):
        return format(x, '.9g')

    def signed(x):
        return format(x, '+.6g')

    def percent(x):
        return format(100 * x, '.2f') + '%'

    lines = [
        '# E581：已有短训输出的姿态/脸部折中复核', '',
        '已完成一次纯CPU、只读评分JSON的复核；64例及原173指标、5985物理量均保持原始绑定。新增GPU调用、训练更新、生成、参数点均为0。', '',
        '## 主线判断', '',
        '**结束“当前x0配方优于velocity”的短训筛选分支，保留velocity参照，不扩大这次训练。** 姿态退化分布在四个臂/手指组，内部帧承担约90.3%的姿态MSE净增量，不能据此只修接缝。脸部收益多数来自非嘴部/下颌通道，不能据此声称口型同步改善。当前证据不支持直接改结构、调权重或延长训练；下一次模型变更需要新的、可区分原因的假设。', '',
        '本次交付就是将已完成真实训练的结果解释清楚并关闭无支持的扩大路线，不再自动排另一轮诊断或GPU任务。原主线仍是联合脸部/手势的质量与效率；已有官方配对和25/50步效率结果继续保留。', '',
        '## 原始主指标保持', '',
        '| 原等源片、先种子后源片平均的指标 | x0初态 | velocity初态 | x0第240步 | velocity第240步 | 终点比值 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for field, label in (('pose_RMS_radians', '姿态RMS，弧度'), ('face_RMSE_coefficients', '脸部RMSE，原系数')):
        table = r['original_RMS_summaries'][field]
        lines.append('| ' + label + ' | ' + ' | '.join(number(table[step][recipe]) for step in ('0', '240') for recipe in ('x0', 'velocity')) + ' | ' + number(table['240']['ratio_x0_over_velocity']) + ' |')
    lines += [
        '', '两配方均从高误差初态明显学习，但x0终点姿态RMS仍高2.26%、脸部RMSE低2.95%。原固定姿态比值≤0.95要求未通过，结果保持`PILOT_NOT_PROMISING`。初始化相同不意味着两种条件配方的初态输出完全相同；上表保留这一差异。', '',
        '## 姿态差异落在哪些关节', '',
        '以下使用平均MSE（弧度平方）做可加分解，**不是对上述平均RMS的百分比拆分**。仍是每源两个种子先平均、8源等权；同一组内按关节均值。', '',
        '| 互不重叠的关节组 | 关节数 | x0 MSE | velocity MSE | 组MSE变化 | 对全47关节MSE差值的加权贡献 | 净增量份额 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    labels = {'left_arm': '左臂', 'right_arm': '右臂', 'left_fingers': '左手指', 'right_fingers': '右手指', 'spine_neck_residual': 'Spine / Neck / Neck1（差额恢复）'}
    for group, row in r['joint_pose_MSE'].items():
        lines.append('| ' + labels[group] + ' | ' + str(row['joint_count']) + ' | ' + number(row['x0']) + ' | ' + number(row['velocity']) + ' | ' + signed(100 * (row['ratio_x0_over_velocity'] - 1)) + '% | ' + signed(row['contribution_to_full_MSE_delta']) + ' | ' + signed(100 * row['contribution_to_full_MSE_delta'] / pose_delta) + '% |')
    lines += ['', '全姿态MSE从velocity的' + number(r['pose_MSE']['velocity']) + '到x0的' + number(r['pose_MSE']['x0']) + '，净差' + signed(pose_delta) + '。四组均退化，右臂组MSE相对升幅最大；Spine/Neck/Neck1小幅改善。残余三关节由全47与其余44关节的加权差额恢复，未冒充逐关节重新评分。', '',
        '## 接缝与内部', '',
        '姿态/脸部重建的60帧中，接缝是第30、40、50帧，共3帧；内部57帧。接缝在0阶指标中指新提交的首帧。速度/加速度/jerk按真实差分模板分别有3/6/9个跨接缝端点，不混用支持集。', '',
        '| 姿态支持集 | 帧数 | x0 MSE | velocity MSE | 局部MSE变化 | 对全段MSE净增量的份额 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for region in ('interior', 'seam'):
        row = r['temporal_component_MSE']['gesture_pose'][region]
        lines.append('| ' + ('内部' if region == 'interior' else '接缝') + ' | ' + str(row['support_count']) + ' | ' + number(row['x0']) + ' | ' + number(row['velocity']) + ' | ' + signed(100*(row['ratio_x0_over_velocity']-1)) + '% | ' + percent(row['contribution_to_full_MSE_delta']/pose_delta) + ' |')
    lines += ['', '接缝局部退化约9.01%，大于内部约4.76%；但接缝只占5%帧数，加权后仅占净增量约9.67%。因此它是问题的一部分，当前数据不支持将主要差异归为接缝问题。', '',
        '## 脸部改善的分布', '',
        '| 通道组 | 通道数 | x0 MSE（系数平方） | velocity MSE | 组MSE变化 | 脸部MSE净降低份额 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for group, row in r['face_channel_MSE'].items():
        lines.append('| ' + ('嘴部/下颌' if group == 'mouth_jaw' else '其他脸部') + ' | ' + str(row['channel_count']) + ' | ' + number(row['x0']) + ' | ' + number(row['velocity']) + ' | ' + signed(100*(row['ratio_x0_over_velocity']-1)) + '% | ' + percent(row['contribution_to_full_MSE_delta']/face_delta) + ' |')
    lines += ['', '两组脸部重建MSE均改善；约85.53%的净降低来自其他脸部24通道，嘴部/下颌27通道约14.47%。这是重建误差，未测音频对齐或感知口型同步。脸部接缝和内部也均改善。', '',
        '## 完整源片与差分指标', '',
        '| 固定监控源片 | 终点姿态RMS比 | 终点脸部RMSE比 | 姿态MSE净增量的有符号份额 |',
        '|---|---:|---:|---:|',
    ]
    for row in r['sourcewise']:
        lines.append('| ' + row['clip'] + ' | ' + number(row['pose_RMS']['ratio_x0_over_velocity']) + ' | ' + number(row['face_RMSE']['ratio_x0_over_velocity']) + ' | ' + signed(100*row['contribution_to_full_MSE_delta']/pose_delta) + '% |')
    lines += ['', 'Scott_0_17贡献约93.38%的全源姿态MSE净增量；这是正负抵消后的份额，不是“93%样本有问题”或因果归因。其余源仍全部保留，不剔除不利源，不据此重定义准入。', '',
        '| 原全段差分误差MSE | x0 / velocity |', '|---|---:|']
    for component in ('gesture_velocity', 'gesture_acceleration', 'gesture_jerk', 'face_velocity', 'face_acceleration', 'face_jerk'):
        lines.append('| ' + component + ' | ' + number(r['temporal_component_MSE'][component]['full']['ratio_x0_over_velocity']) + ' |')
    lines += ['', '这些是对GT的差分误差，沿用原身体log差分/未平行搬运的分量定义，不称协变角加速度；更低jerk误差不能单独证明自然度或动作强度更好。', '',
        '## 验收与证据边界', '',
        '64份评分JSON逐份SHA/字节数核验，2048个全段=接缝+内部加权MSE恒等式通过；所有分量与原173指标逐项一致；脸部通道划分、姿态关节加权差值、8源贡献和初末主指标均回读核对。仅载入标准库与小JSON/源码AST，没有读取模型、原始动作、保留集或封存集。审计计算约' + number(r['CPU_seconds_before_output']) + '秒。', '',
        '本结果是已曝光开发源上的、同一固定短训的事后描述，不是新的通过门槛、显著性/泛化证据或机制干预。完整配方差异含公式和前缀锚定语义，不能把差异归因到单个公式。', '',
        '[机器可读完整分解](descriptive_tradeoff_v1.json) · [原真实训练及评分](../e580_matched_pilot_bank_and_driver_20261020/completed_pilot_summary_zh_v2.md)', '',
    ]
    a.require(r['temporal_partition_checks'] == 2048, 'All original temporal identities')
    report = '\n'.join(lines)
    with (ROOT / a.NS / 'result_summary_zh.md').open('x', encoding='utf8', newline='\n') as stream:
        stream.write(report)
    summary_binding = a.bind(a.NS + '/result_summary_zh.md')
    notice = '> **2026-10-20 E581已有输出CPU复核完成**：64例保持原评分；姿态MSE增量90.33%来自内部帧、四臂/手指组均退化，脸部MSE降低85.53%来自非嘴部/下颌通道。关闭当前x0优越性短筛扩大路线，保留velocity参照；不追加GPU/训练。见[折中分解与主线决定]({link})。'
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT / name
        raw = path.read_bytes()
        nl = b'\r\n' if b'\r\n' in raw else b'\n'
        a.require('E581已有输出CPU复核完成'.encode('utf8') not in raw, 'No duplicate publication')
        line = notice.format(link=('../' if name.startswith('paper-workbench/') else '') + a.NS + '/result_summary_zh.md').encode('utf8') + nl + nl
        if name == 'PROGRESS.md':
            raw = line + raw
        else:
            cut = raw.index(nl) + len(nl)
            raw = raw[:cut] + nl + line + raw[cut:]
        path.write_bytes(raw)
    path = ROOT / 'paper-workbench/experiments.md'
    raw = path.read_bytes()
    nl = b'\r\n' if b'\r\n' in raw else b'\n'
    a.require(b'| E-581 |' not in raw and b'| E-580-R2 |' in raw, 'Unique ledger insertion')
    row = '| E-581 | E580已有64例完整输出CPU分解 | 原JSON/SHA/47关节与51通道互斥划分/真实差分支持 | 内部帧90.33%姿态MSE增量，非嘴部85.53%脸部MSE降低；原短筛未通过 | [分解与决定](../' + a.NS + '/result_summary_zh.md) | 事后描述性MSE恒等式，非机制因果/口型同步/新准入 | 已完成；关闭当前x0扩大路线，无新GPU或训练 |'
    path.write_bytes(raw.replace(b'| E-580-R2 |', row.encode('utf8') + nl + b'| E-580-R2 |', 1))
    current = dict(status='COMPLETED_CPU_TRADEOFF_AUDIT_CURRENT_X0_PILOT_BRANCH_CLOSED',
                   scientific_status_unchanged=r['scientific_status_unchanged'], previous_handoff_binding=r['input_handoff_binding'],
                   summary_binding=summary_binding, audit_binding=a.bind(result_path), new_GPU_calls=0, new_updates=0,
                   next_action=r['next_action'], automatic_followup_experiment=False, default_promotion=False)
    a.save('current_handoff_and_result_v1.json', current)
    a.save('publication_v1.json', dict(status='PUBLISHED_E581_CPU_TRADEOFF', source_binding=a.bind(SELF), summary_binding=summary_binding,
                                      handoff_binding=a.bind(a.NS+'/current_handoff_and_result_v1.json'), audit_binding=a.bind(result_path)))
    print(json.dumps(dict(status=current['status'], summary=summary_binding), ensure_ascii=False))


if __name__ == '__main__':
    main()
