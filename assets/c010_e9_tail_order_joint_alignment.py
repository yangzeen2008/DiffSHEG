"""Attribute the two current E9 tail-order contrasts to original right-arm joints."""
import json
import math
import os
import sys
import time

from assets import c010_e9_tail_order_local as pair
from assets import c010_e9_tail_order_support as support
from assets import c010_e9_tail_order_transfer as transfer
from utils import c010_auxiliary_bundle_prepare_v1 as C


ROOT = pair.ROOT
OUT = ROOT/'logs/c010_fm_e9_tail_order_cross_condition_joint_alignment_LOCAL_20261112_v1'
SOURCE_SHA = 'a25339c003dc15bab79235e6f54a067af9b8fca32347eb5f2a6ce379d9f6cdfd'
ARMS = transfer.ARMS
START, STOP = 3, 10


def read(path):
    return json.loads(path.read_text('utf8'))


def load_captures(folder, record, case, np):
    rows = record['receipts'][:2]
    pair.require(record['label_reads'] == 0 and tuple(row['arm'] for row in rows) == ARMS, 'Current paired generation barrier')
    captures = {}
    for row in rows:
        arm = row['arm']
        path = folder/f'{arm}.npy'
        pair.require(row['case'] == case and row['label_reads'] == 0 and row['fields'] == 800
                     and pair.file_hash(path) == row['file_sha256'], 'Exact prospective capture file')
        array = np.load(path, allow_pickle=False)
        pair.require(array.shape == (60,192) and array.dtype == np.float32 and np.isfinite(array).all()
                     and pair.array_hash(array) == row['committed_sha256'], 'Exact prospective capture array')
        captures[arm] = array
    return captures, rows


def early_joint(b, c, t, n_joints):
    delta = c-b
    error = b-t
    b2, d2, e2 = (float(v.square().sum()) for v in (b, delta, error))
    inner, gt_inner = float((b*delta).sum()), float((error*delta).sum())
    n = b.shape[1]
    scale = 27*n_joints
    cosine = lambda dot, norm: dot/math.sqrt(norm*d2) if norm > 0 and d2 > 0 else None
    return dict(baseline_energy=b2/n, paired_delta_energy=d2/n, baseline_target_error_energy=e2/n,
                baseline_cosine=cosine(inner,b2), baseline_error_cosine=cosine(gt_inner,e2),
                raw_cross_contribution=2*inner/scale, gt_cross_contribution=2*gt_inner/scale,
                paired_contribution=d2/scale, raw_delta_contribution=(d2+2*inner)/scale,
                gt_delta_contribution=(d2+2*gt_inner)/scale)


def late_amplitude(rotations, ids, deps, np):
    matrices = {}
    for name, all_rotations in rotations.items():
        r = all_rotations[:, 20:30, ids]
        matrices[name] = deps['rotation_log'](r[:, :, None].transpose(-1,-2) @ r[:, None, :]).square().sum(-1)[0].numpy()
    b, c, t = (matrices[name] for name in (*ARMS, 'target'))
    summary = support.amplitude_delta(c.mean(-1), b.mean(-1), t.mean(-1))
    change = summary['amplitude_change']
    slope = summary['absolute_cost_change']/change if change else 0.0
    scale = (summary['baseline']+summary['candidate']) * b.size
    difference = (c-b)/scale if scale else np.zeros_like(b)
    lags = np.abs(np.arange(10)[:, None]-np.arange(10)[None, :])
    rows = []
    for joint in range(len(ids)):
        totals = {f'{lo}:{hi}': float(difference[:, :, joint][(lags >= lo) & (lags < hi)].sum()) for lo, hi in support.LAG_BINS}
        joint_base, joint_candidate, joint_target = (math.sqrt(float(x[:, :, joint].mean())) for x in (b,c,t))
        rows.append(dict(baseline_rms=joint_base,candidate_rms=joint_candidate,target_rms=joint_target,
                         standalone_signed_baseline_error=joint_base-joint_target,
                         standalone_signed_candidate_error=joint_candidate-joint_target,
                         group_amplitude_contribution=sum(totals.values()),
                         group_absolute_cost_contribution=slope*sum(totals.values()),
                         group_cost_contribution_by_lag={key: slope*value for key, value in totals.items()}))
    support.require_close(sum(row['group_amplitude_contribution'] for row in rows),change,'Four-joint late amplitude closure')
    return rows, summary


def analyze(captures, target, stats, deps, reference, np):
    torch = deps['torch']
    options = dict(mean_axis_angle=stats['aa_mean'].copy(),std_axis_angle=stats['aa_std'].copy(),
                   face_mean=stats['face_mean'].copy(),face_std=stats['face_std'].copy())
    ids = deps['groups'](deps['names'])[0]['right_arm']
    names = [deps['names'][i] for i in ids]
    rotations, jerk = {}, {}
    for name, values in {**captures, 'target': target}.items():
        rotations[name], face = deps['physical'](torch.from_numpy(values[None,:30].astype(np.float64)), **options)
        jerk[name] = deps['temporal'](rotations[name], face, 1/15)[0][-1][:, :STOP-START, ids]
    early = [early_joint(*(jerk[arm][:,:,i] for arm in (*ARMS,'target')),len(ids)) for i in range(len(ids))]
    for key, metric in (('raw_cross_contribution','raw_cross'),('gt_cross_contribution','gt_cross'),('paired_contribution','paired'),
                        ('raw_delta_contribution','raw_delta'),('gt_delta_contribution','gt_delta')):
        support.require_close(sum(row[key] for row in early), reference['d3'][metric]['bins']['3:10']['contribution_to_full_mean'],key)
    late, summary = late_amplitude(rotations, ids, deps, np)
    for key in ('baseline','candidate','target','absolute_cost_change'):
        support.require_close(summary[key], reference['amplitude']['20:30'][key],key)
    for lo, hi in support.LAG_BINS:
        key = f'{lo}:{hi}'
        support.require_close(sum(row['group_cost_contribution_by_lag'][key] for row in late),
                              reference['amplitude']['20:30']['lag_bins'][key]['absolute_cost_change'], f'Lag {key}')
    joints = {name: dict(early=early[i], late=late[i]) for i,name in enumerate(names)}
    raw_dominant = min(joints,key=lambda name:joints[name]['early']['raw_delta_contribution'])
    cross_dominant = min(joints,key=lambda name:joints[name]['early']['raw_cross_contribution'])
    late_dominant = max(joints,key=lambda name:abs(joints[name]['late']['group_absolute_cost_contribution']))
    return dict(joints=joints, early_largest_raw_reduction=raw_dominant, early_most_negative_cross=cross_dominant,
                late_largest_absolute_cost_contributor=late_dominant, checks=13)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(transfer.OUT/'final_state.json') == SOURCE_SHA, 'Bound v835 comparison')
    recent = read(transfer.OUT/'final_state.json')
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md') == recent['current_sha256'], 'Current v835 entry')
    v834 = read(pair.read_bound(recent['source_state']))
    v833 = read(pair.read_bound(v834['source_state']))
    reference = {'03000': read(pair.read_bound(recent['metrics']))['localization']['right_arm'],
                 '04000': read(pair.read_bound(v834['result']))['result']['reverse_tail_pose']['right_arm']}
    barriers = {'03000': read(pair.read_bound(recent['generation'])),
                '04000': read(pair.read_bound(v833['new_capture_barrier']))}
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
              hypothesis='The same right-arm joint has the largest early raw D3 reduction and largest absolute late amplitude cost contribution in both conditions.',
              early_d3_endpoints=[3,9], late_amplitude_frames=[20,29], cases=['03000','04000'],
              zero_model_calls=True, score_label_pack_loads=1,retry=False))
    import numpy as np
    from utils import c010_arm_screen_metrics as metric

    cases = {'03000':(transfer.OUT,transfer.CASE), '04000':(support.SOURCE,pair.CASE)}
    captures = {key:load_captures(folder,barriers[key],case,np) for key,(folder,case) in cases.items()}
    pair.require([r['draws'] for r in captures['03000'][1]] == [r['draws'] for r in captures['04000'][1]], 'Equal noise hashes across current conditions')
    with np.load(pair.read_bound(info['source_inputs']['loss_labels']),allow_pickle=False) as label:
        package = {key:label[key] for key in label.files}
    deps = metric._dependencies()
    result = {key:analyze(captures[key][0],*C._target(package,case),deps,reference[key],np) for key,(_,case) in cases.items()}
    pair.require(not deps['torch'].cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules), 'CPU analysis boundary')
    early = {row['early_largest_raw_reduction'] for row in result.values()}
    late = {row['late_largest_absolute_cost_contributor'] for row in result.values()}
    pair.save(OUT/'result.json',dict(status='COMPLETE_E9_JOINT_ALIGNMENT',result=result,
              hypothesis_supported=len(early | late)==1,same_early_joint=len(early)==1,same_late_joint=len(late)==1,
              checks=sum(row['checks'] for row in result.values()),model_calls=0,training_steps=0,label_pack_loads=1,
              historical_capture_reads=0,prospective_capture_reads=4,seconds=time.monotonic()-started,
              naturalness='UNKNOWN',coordination='UNKNOWN'))


if __name__ == '__main__':
    main()
